import { createLocalAudioTrack, ConnectionState, Room, RoomEvent, Track } from "livekit-client";
import type { LocalAudioTrack, AudioCaptureOptions, RemoteParticipant, RemoteTrack, RemoteTrackPublication } from "livekit-client";

export const audioConstraints = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
};

export type AudioSelection = { microphone: string; speaker: string };
export type AudioElement = HTMLAudioElement & { setSinkId?: (id: string) => Promise<void> };
export type MediaState = {
  connection: ConnectionState;
  microphoneMuted: boolean;
  speakerMuted: boolean;
  playbackBlocked: boolean;
  quality: string;
  level: number;
  remoteSpeaking: boolean;
};

type Grant = { url: string; token: string; lease_seconds: number };
type AudioStatus = { connection_state: string; audio_ready: boolean; audio_track_sid: string | null };
type CallRequest = <T>(path: string, body?: object, keepalive?: boolean) => Promise<T>;

export function audioError(error: unknown) {
  if (error instanceof DOMException) {
    if (error.name === "NotAllowedError") return "Microphone access was denied. Allow it in this browser’s site settings.";
    if (error.name === "NotFoundError" || error.name === "OverconstrainedError") return "No microphone was found. Connect a microphone and try again.";
    if (error.name === "NotReadableError") return "The microphone could not be opened. Check the device and try again.";
  }
  return error instanceof Error ? error.message : "Audio is unavailable.";
}

export async function openMicrophone(device: string) {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    throw new Error("Open the station interface on localhost or trusted HTTPS to use its microphone.");
  }
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: {
      ...audioConstraints, deviceId: device ? { exact: device } : undefined,
    } });
  } catch (error) {
    if (!device || !(error instanceof DOMException) || !["NotFoundError", "OverconstrainedError"].includes(error.name)) {
      throw error;
    }
    return navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
  }
}

export async function outputTo(element: AudioElement, speaker: string) {
  if (element.setSinkId) {
    try {
      await element.setSinkId(speaker);
    } catch {
      await element.setSinkId("").catch(() => undefined);
    }
  }
}

export class CallAudio {
  private room = new Room({ audioCaptureDefaults: audioConstraints });
  private remote: { track: RemoteTrack; sid: string; element: AudioElement } | null = null;
  private microphone: LocalAudioTrack | null = null;
  private disposed = false;
  private reporting = false;
  private reportAgain = false;
  private leaseUntil = 0;
  private timer: number | undefined;
  private heartbeatAt = 0;
  private microphoneMuted = false;
  private speakerMuted = false;
  private playbackBlocked = false;
  private stopping: Promise<void> | null = null;
  private selection: AudioSelection;

  constructor(
    readonly id: string,
    private peer: string,
    selection: AudioSelection,
    private heartbeat: number,
    private request: CallRequest,
    private changed: (state: MediaState) => void,
    private failed: (error: string) => void,
  ) {
    this.selection = selection;
    this.room
      .on(RoomEvent.TrackPublished, (publication, participant) => this.subscribe(publication, participant))
      .on(RoomEvent.TrackSubscribed, (track, publication, participant) => this.attach(track, publication, participant))
      .on(RoomEvent.TrackUnsubscribed, track => {
        if (this.remote?.track === track) {
          this.detachAudio();
          this.update();
        }
      })
      .on(RoomEvent.ConnectionStateChanged, state => {
        this.update();
        if (state === ConnectionState.Disconnected && !this.disposed) {
          this.failure("The media connection closed. Call again to reconnect.");
        }
      })
      .on(RoomEvent.AudioPlaybackStatusChanged, () => {
        this.playbackBlocked = !this.room.canPlaybackAudio;
        this.render();
      })
      .on(RoomEvent.LocalTrackPublished, () => this.render())
      .on(RoomEvent.TrackMuted, () => this.render())
      .on(RoomEvent.TrackUnmuted, () => this.render());
  }

  unlock() {
    void this.room.startAudio().catch(() => { this.playbackBlocked = true; this.render(); });
    if (this.remote) void this.play(this.remote.element);
  }

  async start() {
    try {
      const started = performance.now();
      const grant = await this.request<Grant>(`/${this.id}/media-token`, {});
      if (this.disposed) return;
      this.leaseUntil = started + grant.lease_seconds * 1000;
      this.timer = window.setInterval(() => {
        if (performance.now() >= this.leaseUntil) {
          this.failure("The station lost call authorization. Media has stopped.");
          return;
        }
        this.render();
        if (performance.now() >= this.heartbeatAt) this.update();
      }, 250);
      await this.room.connect(grant.url, grant.token, { autoSubscribe: false });
      if (this.disposed) {
        await this.room.disconnect();
        return;
      }
      for (const participant of this.room.remoteParticipants.values()) {
        for (const publication of participant.trackPublications.values()) {
          this.subscribe(publication, participant);
        }
      }
      await this.publishMicrophone();
      this.update();
    } catch (error) {
      if (!this.disposed) this.failure(audioError(error));
    }
  }

  private async publishMicrophone() {
    const options: AudioCaptureOptions = { ...audioConstraints, deviceId: this.selection.microphone || undefined };
    let microphone: LocalAudioTrack;
    try {
      microphone = await createLocalAudioTrack(options);
    } catch (error) {
      if (!options.deviceId || !(error instanceof DOMException) || !["NotFoundError", "OverconstrainedError"].includes(error.name)) {
        throw error;
      }
      microphone = await createLocalAudioTrack(audioConstraints);
    }
    if (this.disposed) {
      microphone.stop();
      return;
    }
    this.microphone = microphone;
    const publication = await this.room.localParticipant.publishTrack(microphone, { source: Track.Source.Microphone });
    if (this.microphoneMuted) await publication.mute();
  }

  private expected(publication: RemoteTrackPublication, participant: RemoteParticipant) {
    return participant.identity === this.peer && publication.kind === Track.Kind.Audio
      && publication.source === Track.Source.Microphone;
  }

  private subscribe(publication: RemoteTrackPublication, participant: RemoteParticipant) {
    if (!this.disposed && this.expected(publication, participant)) publication.setSubscribed(true);
  }

  private attach(track: RemoteTrack, publication: RemoteTrackPublication, participant: RemoteParticipant) {
    if (this.disposed || !this.expected(publication, participant)) {
      publication.setSubscribed(false);
      return;
    }
    this.detachAudio();
    const element = track.attach() as AudioElement;
    element.muted = this.speakerMuted;
    element.hidden = true;
    document.body.append(element);
    this.remote = { track, sid: publication.trackSid, element };
    void outputTo(element, this.selection.speaker).then(() => this.play(element));
    this.update();
  }

  private async play(element: AudioElement) {
    if (this.disposed || element !== this.remote?.element) return;
    try {
      await element.play();
      this.playbackBlocked = false;
    } catch {
      this.playbackBlocked = true;
    }
    this.render();
  }

  private detachAudio() {
    if (!this.remote) return;
    this.remote.track.detach(this.remote.element);
    this.remote.element.remove();
    this.remote = null;
  }

  private render() {
    if (this.disposed) return;
    const participant = this.room.localParticipant;
    this.changed({
      connection: this.room.state,
      microphoneMuted: this.microphoneMuted,
      speakerMuted: this.speakerMuted,
      playbackBlocked: this.playbackBlocked,
      quality: participant.connectionQuality,
      level: this.microphoneMuted ? 0 : participant.audioLevel || 0,
      remoteSpeaking: Boolean(this.room.remoteParticipants.get(this.peer)?.isSpeaking),
    });
  }

  private update() {
    this.render();
    if (this.disposed || !this.leaseUntil) return;
    if (this.reporting) {
      this.reportAgain = true;
      return;
    }
    this.reporting = true;
    const started = performance.now();
    this.heartbeatAt = started + this.heartbeat * 1000;
    const report: AudioStatus = {
      connection_state: this.room.state === ConnectionState.SignalReconnecting ? "reconnecting" : this.room.state,
      audio_ready: Boolean(this.remote?.track && this.room.state === ConnectionState.Connected),
      audio_track_sid: this.remote?.sid ?? null,
    };
    void this.request<{ lease_seconds: number }>(`/${this.id}/media-status`, report)
      .then(result => { this.leaseUntil = started + result.lease_seconds * 1000; })
      .catch(error => {
        if (error.status === 404 || error.status === 409 || error.status === 410) {
          this.failure("LOS ended the station media session.");
        }
      })
      .finally(() => {
        this.reporting = false;
        if (this.reportAgain) {
          this.reportAgain = false;
          this.update();
        }
      });
  }

  async toggleMicrophone() {
    const track = this.room.localParticipant.getTrackPublication(Track.Source.Microphone);
    if (!track?.track) return;
    try {
      if (track.isMuted) await track.unmute();
      else await track.mute();
      this.microphoneMuted = track.isMuted;
      this.render();
    } catch (error) {
      this.failure(audioError(error));
    }
  }

  toggleSpeaker() {
    this.speakerMuted = !this.speakerMuted;
    if (this.remote) this.remote.element.muted = this.speakerMuted;
    this.render();
  }

  async select(selection: AudioSelection, force = false) {
    const microphoneChanged = this.selection.microphone !== selection.microphone;
    this.selection = selection;
    if (this.remote) await outputTo(this.remote.element, selection.speaker);
    if (this.disposed || this.room.state !== ConnectionState.Connected) return;
    try {
      if (microphoneChanged || force) {
        const switched = await this.room.switchActiveDevice("audioinput", selection.microphone || "default");
        if (!switched && !this.disposed) throw new Error("The selected microphone could not be opened.");
      }
    } catch (error) {
      try {
        if (this.disposed) return;
        const switched = await this.room.switchActiveDevice("audioinput", "default");
        if (!switched && !this.disposed) this.failure(audioError(error));
      } catch {
        this.failure(audioError(error));
      }
    }
  }

  private failure(message: string) {
    if (!this.disposed) {
      void this.stop();
      this.failed(message);
    }
  }

  stop() {
    if (!this.stopping) {
      this.disposed = true;
      window.clearInterval(this.timer);
      this.detachAudio();
      this.microphone?.stop();
      this.microphone = null;
      this.stopping = this.room.disconnect(true).catch(() => undefined);
    }
    return this.stopping;
  }
}
