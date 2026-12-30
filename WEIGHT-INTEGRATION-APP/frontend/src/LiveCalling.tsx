import { useCallback, useEffect, useRef, useState } from "react";
import { ConnectionState } from "livekit-client";
import CallAudioSettings, { tone } from "./CallAudioSettings";
import { CallControl } from "./CallControls";
import { Icon, IconButton, StatusLabel } from "./UiControls";
import CallAudit, { InstructionLanguage } from "./CallAudit";
import type { AuditLanguage, AuditView } from "./CallAudit";
import { audioError, CallAudio, openMicrophone, outputTo } from "./callAudio";
import type { AudioSelection, MediaState } from "./callAudio";
import "./liveCalling.css";

type Target = "branch_admin" | "super_admin";
type CallStatus = "RINGING" | "CONNECTING" | "ACTIVE" | "RECONNECTING" | "ENDING"
  | "COMPLETED" | "DECLINED" | "CANCELLED" | "MISSED" | "FAILED";
type Call = {
  call_id: string;
  status: CallStatus;
  target_type: Target | "station";
  accepted_user_id: string | number | null;
  accepted_user_name?: string;
  caller_name: string;
  outgoing: boolean;
  can_answer: boolean;
  can_cancel: boolean;
  can_end: boolean;
  local_stopping?: boolean;
  requested_at: string;
  connected_at: string | null;
  ended_at: string | null;
  server_time: string;
  end_reason?: string;
};
type Station = {
  enabled: boolean;
  online: boolean;
  events_online: boolean;
  station_id: string;
  machine_name: string;
  branch: string;
  branch_code: string;
  operation_state: string;
  callable: boolean;
  camera_ready: boolean;
  camera_sharing: boolean;
  call: Call | null;
  outcome: Call | null;
  owner: boolean;
  owned_elsewhere: boolean;
  ring_seconds: number;
  heartbeat_seconds: number;
  error: string | null;
  audit_language?: AuditLanguage;
  audit?: AuditView;
};
type Recipients = { target_type: Target; available?: boolean }[];

const labels: Record<CallStatus, string> = {
  RINGING: "Ringing", CONNECTING: "Connecting media", ACTIVE: "Connected", RECONNECTING: "Reconnecting",
  ENDING: "Ending call", COMPLETED: "Call completed", DECLINED: "Call declined", CANCELLED: "Call cancelled",
  MISSED: "No answer", FAILED: "Call failed",
};
const targetLabel = (target: Call["target_type"]) =>
  target === "branch_admin" ? "Branch Admin" : target === "super_admin" ? "Super Admin" : "Administrator";
const targetDescriptions: Record<Target, string> = {
  branch_admin: "Contact the administrator of this assigned branch.",
  super_admin: "Contact the authorized central administrator.",
};

class RequestError extends Error {
  constructor(readonly status: number, readonly code: string | undefined, message: string) {
    super(message);
  }
}

export function CallIcon() {
  return <Icon name="video" />;
}

function readSelection(): AudioSelection {
  try {
    return {
      microphone: localStorage.getItem("calls.microphone") || "",
      speaker: localStorage.getItem("calls.speaker") || "",
    };
  } catch {
    return { microphone: "", speaker: "" };
  }
}

function elapsed(start?: string | null, end?: string | null) {
  if (!start || !end) return "—";
  const seconds = Math.max(0, Math.floor((Date.parse(end) - Date.parse(start)) / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

type Props = { open: boolean; returnLabel: string; navigate: (value: boolean) => void; onIncoming: (value: boolean) => void };

export default function LiveCalling({ open, returnLabel, navigate, onIncoming }: Props) {
  const [tab] = useState(() => crypto.randomUUID());
  const [station, setStation] = useState<Station | null>(null);
  const [target, setTarget] = useState<Target>("branch_admin");
  const [recipients, setRecipients] = useState<Recipients>([]);
  const [page, setPage] = useState<"home" | "audio" | "history">("home");
  const [history, setHistory] = useState<Call[]>([]);
  const [historyPage, setHistoryPage] = useState(0);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [selection, setSelection] = useState(readSelection);
  const selectionRef = useRef(selection);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [microphone, setMicrophone] = useState("Microphone permission unchecked");
  const [mediaState, setMediaState] = useState<MediaState | null>(null);
  const [error, setError] = useState("");
  const [working, setWorking] = useState(false);
  const pending = useRef(false);
  const [soundBlocked, setSoundBlocked] = useState(false);
  const [showChat, setShowChat] = useState(true);
  const [newGuidance, setNewGuidance] = useState(false);
  const [showAudio, setShowAudio] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [dismissed, setDismissed] = useState<string | null>(null);
  const audio = useRef<CallAudio | null>(null);
  const retired = useRef<string | null>(null);
  const callPanel = useRef<HTMLElement>(null);
  const ringingTone = useRef<ReturnType<typeof tone> | null>(null);
  const controls = useRef<HTMLDivElement>(null);
  const ringPanel = useRef<HTMLElement>(null);
  const hangupRef = useRef(false);
  const call = station?.call;
  const ringing = call?.status === "RINGING" && (station?.owner || call.can_answer) && (station?.ring_seconds ?? 0) > 0;
  const incoming = Boolean(ringing && call?.can_answer && !station?.owned_elsewhere
    && station?.operation_state !== "CAPTURE_ACTIVE" && station?.operation_state !== "CAPTURE_RESERVED");
  const inMedia = Boolean(call && ["CONNECTING", "ACTIVE", "RECONNECTING", "ENDING"].includes(call.status));
  const active = Boolean(call && inMedia && station?.owner);
  const available = Boolean(station?.enabled && station.online && station.camera_ready && station.callable
    && station.operation_state === "AVAILABLE" && !call);

  useEffect(() => {
    if (!active) return;
    setShowChat(true);
    setNewGuidance(false);
    setShowAudio(false);
    callPanel.current?.focus();
  }, [active, call?.call_id]);

  const request = useCallback(async function <T>(path: string, body?: object, keepalive = false): Promise<T> {
    const response = await fetch(`/api/calls${path}`, {
      method: body ? "POST" : "GET",
      headers: { "X-Call-Tab": tab, ...(body ? { "Content-Type": "application/json" } : {}) },
      body: body ? JSON.stringify(body) : undefined,
      keepalive,
      cache: "no-store",
      signal: keepalive ? undefined : AbortSignal.timeout(8500),
    });
    if (!response.ok) {
      const data = await response.json().catch(() => null);
      const detail = data?.detail;
      throw new RequestError(response.status, detail?.code, detail?.message
        || (typeof detail === "string" ? detail : "The station could not complete this call action."));
    }
    return response.json() as Promise<T>;
  }, [tab]);

  useEffect(() => {
    let alive = true;
    let socket: WebSocket | undefined;
    let retry: number | undefined;
    let delay = 500;
    function connect() {
      const protocol = location.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(`${protocol}//${location.host}/ws/calls`);
      socket.onopen = () => socket?.send(tab);
      socket.onmessage = event => {
        if (alive) {
          delay = 500;
          setStation(JSON.parse(event.data) as Station);
        }
      };
      socket.onclose = () => {
        if (alive) {
          retry = window.setTimeout(connect, delay);
          delay = Math.min(delay * 2, 8000);
        }
      };
    }
    const fallback = window.setInterval(() => {
      if (socket?.readyState !== WebSocket.OPEN) {
        void request<Station>("/status").then(state => {
          if (alive) setStation(state);
        }).catch(() => {
          if (alive) setStation(previous => previous && { ...previous, online: false, events_online: false });
        });
      }
    }, 1500);
    connect();
    return () => {
      alive = false;
      clearInterval(fallback);
      clearTimeout(retry);
      socket?.close();
    };
  }, [request, tab]);

  useEffect(() => onIncoming(incoming), [incoming, onIncoming]);

  const refreshDevices = useCallback(async () => {
    const list = await navigator.mediaDevices?.enumerateDevices().catch(() => []) ?? [];
    setDevices(list);
    return list;
  }, []);
  useEffect(() => {
    void refreshDevices();
  }, [refreshDevices]);

  const select = useCallback((value: AudioSelection, force = false) => {
    selectionRef.current = value;
    setSelection(value);
    try {
      localStorage.setItem("calls.microphone", value.microphone);
      localStorage.setItem("calls.speaker", value.speaker);
    } catch {
      // Storage may be unavailable in a managed browser.
    }
    void audio.current?.select(value, force);
  }, []);
  useEffect(() => {
    const update = () => {
      void refreshDevices().then(list => {
        const saved = selectionRef.current;
        const microphone = list.some(device => device.kind === "audioinput" && device.deviceId === saved.microphone)
          ? saved.microphone : "";
        const speaker = list.some(device => device.kind === "audiooutput" && device.deviceId === saved.speaker)
          ? saved.speaker : "";
        if (!list.some(device => device.kind === "audioinput")) setMicrophone("No microphone detected");
        select({ microphone, speaker }, Boolean(audio.current));
      });
    };
    navigator.mediaDevices?.addEventListener("devicechange", update);
    return () => navigator.mediaDevices?.removeEventListener("devicechange", update);
  }, [refreshDevices, select]);

  useEffect(() => {
    if (!open || !station?.enabled || !station.online) return;
    let alive = true;
    void request<Recipients>("/recipients").then(value => {
      if (alive) setRecipients(value);
    }).catch(() => undefined);
    return () => { alive = false; };
  }, [open, request, station?.enabled, station?.online, station?.outcome?.call_id]);

  useEffect(() => {
    if (!open || page !== "history") return;
    let alive = true;
    setLoadingHistory(true);
    void request<Call[]>(`/history?limit=25&offset=${historyPage * 25}`)
      .then(value => { if (alive) setHistory(value); })
      .catch(error => { if (alive) setError(audioError(error)); })
      .finally(() => { if (alive) setLoadingHistory(false); });
    return () => { alive = false; };
  }, [open, page, historyPage, request, station?.outcome?.call_id]);

  const playRinging = useCallback(async () => {
    ringingTone.current ??= tone();
    const element = ringingTone.current.element;
    try {
      await element.play();
      setSoundBlocked(false);
      void outputTo(element, selectionRef.current.speaker);
    } catch {
      setSoundBlocked(true);
    }
  }, []);
  useEffect(() => {
    if ((!incoming && !(ringing && station?.owner && call?.outgoing)) || !call) return;
    ringPanel.current?.focus();
    void playRinging();
    const timer = window.setInterval(() => { void playRinging(); }, 1900);
    return () => {
      window.clearInterval(timer);
      ringingTone.current?.element.pause();
      if (ringingTone.current) ringingTone.current.element.currentTime = 0;
    };
  }, [ringing, incoming, call?.call_id, call?.outgoing, station?.owner, playRinging]);

  const stopAudio = useCallback(async (id: string, keepalive = false) => {
    const client = audio.current;
    if (client?.id !== id) return;
    audio.current = null;
    retired.current = id;
    setMediaState(null);
    const stopping = client.stop();
    if (!keepalive) await stopping;
    await request(`/${id}/detached`, {}, keepalive).catch(() => undefined);
  }, [request]);

  useEffect(() => {
    const id = call?.call_id;
    if (!id || !active || call.local_stopping || call.status === "ENDING") {
      if (audio.current) void stopAudio(audio.current.id);
      return;
    }
    if (!call.accepted_user_id || audio.current?.id === id || retired.current === id) return;
    const joinRequest: typeof request = async <T,>(path: string, body?: object, keepalive?: boolean) => {
      if (!path.endsWith("/media-token")) return request<T>(path, body, keepalive);
      const started = performance.now();
      for (;;) {
        if (retired.current === id) throw new Error("The call has ended.");
        try {
          return await request<T>(path, body, keepalive);
        } catch (error) {
          if (!(error instanceof RequestError) || error.code !== "room_pending" || performance.now() - started >= 14000) {
            throw error;
          }
          await new Promise(resolve => window.setTimeout(resolve, 600));
        }
      }
    };
    const client = new CallAudio(id, `los:${call.accepted_user_id}`, selectionRef.current, station?.heartbeat_seconds ?? 5,
      joinRequest, setMediaState, message => {
        setError(message);
        void stopAudio(id);
      });
    audio.current = client;
    void client.start();
  }, [active, call?.call_id, call?.accepted_user_id, call?.status, call?.local_stopping, request, stopAudio, station?.heartbeat_seconds]);

  useEffect(() => {
    const leave = () => {
      if (audio.current) void stopAudio(audio.current.id, true);
      else if (station?.owner && call?.can_cancel) {
        void request(`/${call.call_id}/cancel`, { client_request_id: crypto.randomUUID() }, true).catch(() => undefined);
      }
    };
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, [call?.call_id, call?.can_cancel, request, station?.owner, stopAudio]);

  useEffect(() => {
    const changed = () => setFullscreen(document.fullscreenElement === callPanel.current);
    document.addEventListener("fullscreenchange", changed);
    return () => document.removeEventListener("fullscreenchange", changed);
  }, []);
  useEffect(() => () => {
    audio.current && void audio.current.stop();
    ringingTone.current?.dispose();
  }, []);

  async function action(work: () => Promise<void>) {
    if (pending.current) return;
    pending.current = true;
    setWorking(true);
    setError("");
    try {
      await work();
    } catch (error) {
      setError(audioError(error));
    } finally {
      pending.current = false;
      setWorking(false);
    }
  }

  async function preflight() {
    // Unlock playback in the same click as the operator's call consent.
    ringingTone.current ??= tone();
    const sound = ringingTone.current.element;
    sound.pause();
    sound.muted = true;
    void sound.play().catch(() => undefined);
    try {
      const stream = await openMicrophone(selectionRef.current.microphone);
      stream.getTracks().forEach(track => track.stop());
      setMicrophone("Microphone ready");
      const current = await refreshDevices();
      const saved = selectionRef.current;
      if (saved.microphone && !current.some(device => device.deviceId === saved.microphone && device.kind === "audioinput")) {
        select({ ...saved, microphone: "" });
      }
    } catch (error) {
      setMicrophone("Microphone needs attention");
      throw error;
    } finally {
      sound.pause();
      sound.currentTime = 0;
      sound.muted = false;
    }
  }

  function startCall(group: Target) {
    if (!available) return;
    void action(async () => {
      await preflight();
      const result = await request<Station>("", { target_type: group, client_request_id: crypto.randomUUID() });
      setStation(result);
      setDismissed(null);
      setPage("home");
      navigate(true);
    });
  }

  function callAction(name: "accept" | "reject" | "cancel" | "end") {
    if (!call) return;
    void action(async () => {
      if (name === "accept") {
        await preflight();
        navigate(true);
      }
      if (name === "end") {
        hangupRef.current = true;
        // Stop local publication immediately and let LOS record the operator's End Call.
        if (audio.current?.id === call.call_id) void audio.current.stop();
      }
      try {
        setStation(await request<Station>(`/${call.call_id}/${name}`, { client_request_id: crypto.randomUUID() }));
      } finally {
        if (name === "end") {
          void stopAudio(call.call_id);
          hangupRef.current = false;
        }
      }
    });
  }

  const outcome = station?.outcome;
  const settings = (
    <CallAudioSettings selection={selection} select={select} devices={devices} refresh={refreshDevices}
      microphone={microphone} setMicrophone={setMicrophone} active={active} level={mediaState?.level ?? 0} />
  );
  const ringLabel = `${Math.ceil(station?.ring_seconds ?? 0)} seconds remaining`;
  const stationLabel = [station?.station_id, station?.branch].filter(Boolean).join(" · ");
  const canCall = (group: Target) => recipients.find(entry => entry.target_type === group)?.available !== false;
  const reconnecting = call?.status === "RECONNECTING" || mediaState?.connection === ConnectionState.Reconnecting;
  const activeStatus = hangupRef.current || call?.local_stopping ? "Stopping media" : reconnecting
    ? "Reconnecting" : call ? labels[call.status] : "";

  const participant = call?.accepted_user_name || (call?.outgoing ? targetLabel(call.target_type) : call?.caller_name) || "Administrator";
  const quality = mediaState && mediaState.quality !== "unknown" ? mediaState.quality : "measuring";
  const audit = station?.audit;
  const weight = audit?.weight;
  const cameraLabel = station?.camera_sharing ? "Camera sharing" : "Local camera preview";

  return <>
    {open && <main className="callingHome">
      <header className="callPageHeader">
        <IconButton name="back" label={returnLabel} className="secondaryTool" onClick={() => { setPage("home"); navigate(false); }} />
        <div><h2>Live Video Calling</h2><p>{station?.machine_name || "Station"} · {stationLabel || "Loading station…"}</p></div>
        <nav className="callNav" aria-label="Calling views">
          <IconButton name="video" label="New call" className="secondaryTool" aria-current={page === "home" ? "page" : undefined} onClick={() => setPage("home")} />
          <IconButton name="history" label="Call history" className="secondaryTool" aria-current={page === "history" ? "page" : undefined} onClick={() => { setHistoryPage(0); setPage("history"); }} />
          <IconButton name="settings" label="Audio settings" className="secondaryTool" aria-current={page === "audio" ? "page" : undefined} onClick={() => setPage("audio")} />
        </nav>
      </header>
      <div className="callTelemetry" aria-label="Station readiness">
        <StatusLabel tone={!station ? "working" : !station.online ? "danger" : station.events_online ? "success" : "warning"}>
          {station ? station.online ? station.events_online ? "LOS connected" : "LOS connected via REST" : "LOS offline" : "Checking LOS…"}
        </StatusLabel>
        <StatusLabel tone={!station ? "neutral" : station.operation_state === "AVAILABLE" ? "success" : "warning"}>
          {!station ? "Testbed unknown" : station.operation_state === "AVAILABLE" ? "Testbed available" : station.operation_state === "RECOVERY_REQUIRED" ? "Testbed recovering" : "Testbed reserved"}
        </StatusLabel>
        <StatusLabel tone={station ? station.camera_ready ? "success" : "danger" : "neutral"}>
          {!station ? "Camera unknown" : station.camera_ready ? "Camera ready" : "Camera unavailable"}
        </StatusLabel>
        <StatusLabel tone={microphone === "Microphone ready" ? "success" : microphone === "Microphone permission unchecked" ? "neutral" : "warning"}>
          {microphone}
        </StatusLabel>
        {station?.branch_code && <span className="callBranch" title="Branch code">Branch {station.branch_code}</span>}
      </div>
      {(error || station?.error) && !active && <p className="callError" role="alert">{error || station?.error}</p>}
      {station?.online && !station.enabled && !station.error && <p role="status">Live calling is disabled on LOS.</p>}
      {station?.owned_elsewhere && <p role="status">Another station tab controls this call.</p>}
      {page === "audio" && <>
        {settings}
        {station?.audit_language && <InstructionLanguage language={station.audit_language} save={language => {
          void action(async () => {
            await request("/audit-language", { language });
            setStation(await request<Station>("/status"));
          });
        }} />}
      </>}
      {page === "history" && <section className="callHistory">
        <h3>Call history</h3>
        {loadingHistory && <p role="status">Loading history…</p>}
        {!loadingHistory && !history.length && <p>No calls on this page.</p>}
        {history.length > 0 && <div className="callHistoryTable"><table>
          <thead><tr><th>Direction</th><th>Administrator</th><th>Requested</th><th>Status</th><th>Duration</th><th>Action</th></tr></thead>
          <tbody>{history.map(item => <tr key={item.call_id}>
            <td>{item.outgoing ? "Outgoing" : "Incoming"}</td>
            <td>{item.outgoing ? targetLabel(item.target_type) : item.caller_name}</td>
            <td>{new Date(item.requested_at).toLocaleString()}</td>
            <td>{labels[item.status]}</td>
            <td>{elapsed(item.connected_at, item.ended_at)}</td>
            <td>{item.outgoing && item.target_type !== "station" && <IconButton name="reconnect" label={`Call ${targetLabel(item.target_type)} again`} className="secondaryTool" disabled={working || !available || !canCall(item.target_type)}
              onClick={() => { if (item.target_type !== "station") startCall(item.target_type); }} />}</td>
          </tr>)}</tbody>
        </table></div>}
        <div className="callActions">
          <IconButton name="back" label="Previous call history page" className="secondaryTool" disabled={historyPage === 0 || loadingHistory} onClick={() => setHistoryPage(value => value - 1)} />
          <IconButton name="forward" label="Next call history page" className="secondaryTool" disabled={history.length < 25 || loadingHistory} onClick={() => setHistoryPage(value => value + 1)} />
        </div>
      </section>}
      {page === "home" && <>
        {outcome && dismissed !== outcome.call_id && !call && <div className="callOutcome">
          <div role="status"><StatusLabel tone={outcome.status === "COMPLETED" ? "success" : "warning"}>{labels[outcome.status]}</StatusLabel>{outcome.end_reason === "device_failure" && <p>Media or a station device became unavailable.</p>}</div>
          <div className="callActions">
            {outcome.outgoing && outcome.target_type !== "station" && ["MISSED", "FAILED", "DECLINED"].includes(outcome.status)
              && <IconButton name="reconnect" label={`Call ${targetLabel(outcome.target_type)} again`} className="secondaryTool" disabled={!available || working || !canCall(outcome.target_type)}
                onClick={() => { if (outcome.target_type !== "station") startCall(outcome.target_type); }} />}
            <IconButton name="close" label="Dismiss call outcome" className="secondaryTool" onClick={() => setDismissed(outcome.call_id)} />
          </div>
        </div>}
        <fieldset className="callRecipients">
          <legend>Choose an administrator</legend>
          {(Object.keys(targetDescriptions) as Target[]).map(group => (
            <label key={group}>
              <input type="radio" name="call-recipient" checked={target === group} onChange={() => setTarget(group)} />
              <span><strong>{targetLabel(group)}</strong><small>{targetDescriptions[group]}</small>
                {recipients.some(entry => entry.target_type === group && typeof entry.available === "boolean") &&
                  <small><StatusLabel tone={canCall(group) ? "success" : "warning"}>{canCall(group) ? "Available" : "Unavailable"}</StatusLabel></small>}</span>
            </label>
          ))}
        </fieldset>
        <button title={`Start a video call with ${targetLabel(target)}`} className="primary callStart" disabled={working || !available || !canCall(target)} onClick={() => startCall(target)}>
          <CallIcon /> {working ? "Please wait…" : "Start video call"}
        </button>
      </>}
    </main>}
    {call && (incoming || (ringing && station?.owner && call.outgoing)) && <div className="callBackdrop">
      <section ref={ringPanel} tabIndex={-1} className="ringDialog" role="dialog" aria-modal="true" aria-labelledby="ring-title">
        <div className="ringIcon"><CallIcon /></div>
        <h2 id="ring-title">{incoming ? "Incoming video call" : `Calling ${targetLabel(call.target_type)}`}</h2>
        <p>{incoming ? call.caller_name : labels[call.status]}</p>
        <p>{stationLabel}</p>
        <p className="ringCountdown" aria-label="Ring countdown">{ringLabel}</p>
        {error && <p className="callError" role="alert">{error}</p>}
        {soundBlocked && <button title="Enable the ringtone" className="secondary" onClick={() => void playRinging()}>Enable call sounds</button>}
        <div className="callActions">
          <CallControl name="end" label={incoming ? "Decline call" : "Cancel call"} className="callHangup"
            disabled={working || (!incoming && !call.can_cancel)}
            onClick={() => callAction(incoming ? "reject" : "cancel")} />
          {incoming && <CallControl name="video" label="Accept video call" className="callAnswer"
            disabled={working || !station?.online} onClick={() => callAction("accept")} />}
        </div>
      </section>
    </div>}
    {active && call && <section ref={callPanel} className="activeCall" tabIndex={-1} aria-label="Active video call">
      <header className="activeCallHeader">
        <div className="callIdentity">
          <h2>{participant}</h2>
          {stationLabel && <p>{stationLabel}</p>}
        </div>
        <div className="callHeaderStatus">
          <span className="callSignal" data-quality={quality} title={`Network quality: ${quality}`}><Icon name="signal" />
            <span className="callSrOnly">Network quality: </span>{quality}
          </span>
          <span className="callConnection">
            <span role="status"><StatusLabel tone={call.status === "ACTIVE" && !reconnecting && !call.local_stopping && !hangupRef.current ? "success" : "working"}>{activeStatus}</StatusLabel></span>
            {call.connected_at && <time aria-label="Call duration">{elapsed(call.connected_at, call.ended_at || call.server_time)}</time>}
          </span>
        </div>
      </header>
      <div className="activeCallContent">
        <div className="callPreview">
          <img src="/api/video" alt="Station camera preview" />
          <span className="previewLabel">
            <StatusLabel tone={station?.camera_sharing ? "success" : "neutral"}>{cameraLabel}</StatusLabel>
          </span>
          {weight && <div className="auditWeight">
            <Icon name="scale" />
            <div>
              <output aria-label="Scale weight">{weight.connected ? `${weight.weight_g} g` : "—"}</output>
              <span>{weight.connected ? weight.stable === true ? "Stable" : weight.stable === false
                ? "Unstable" : "Stability unavailable" : weight.status || "No scale reading"}</span>
            </div>
          </div>}
          {audit && (audit.network_error || audit.activity) && <div className="auditActivity" role="status">
            {audit.network_error ? "Waiting for LOS reconnection" : audit.activity}
          </div>}
          <div className="callParticipant" data-speaking={mediaState?.remoteSpeaking || false}>
            <span className="callAvatar" aria-hidden="true">{participant.slice(0, 1).toUpperCase()}</span>
            <div><strong>{participant}</strong>
              <span>{mediaState?.remoteSpeaking ? "Speaking" : "Audio"}</span>
            </div>
          </div>
        </div>
        {audit && <CallAudit key={call.call_id} callId={call.call_id} view={audit} visible={showChat}
          close={() => {
            setShowChat(false);
            controls.current?.querySelector<HTMLButtonElement>('[aria-controls="call-quick-chat"]')?.focus();
          }}
          onUnread={setNewGuidance}
          request={request} output={selection.speaker} speakerMuted={Boolean(mediaState?.speakerMuted)} />}
        {showAudio && <div className="callAudioPopover" id="in-call-audio-settings">{settings}</div>}
      </div>
      <footer className="activeCallFooter">
        {!!error && <p className="callError" role="alert">{error}</p>}
        {mediaState?.playbackBlocked && <button title="Enable audio playback for the call" className="secondary" onClick={() => audio.current?.unlock()}>Enable audio</button>}
        <div className="activeCallControls" ref={controls} role="group" aria-label="Call controls">
          <CallControl name={mediaState?.microphoneMuted ? "micOff" : "mic"} aria-pressed={Boolean(mediaState?.microphoneMuted)}
            label={mediaState?.microphoneMuted ? "Unmute microphone" : "Mute microphone"}
            disabled={!mediaState || mediaState.connection !== ConnectionState.Connected}
            onClick={() => void audio.current?.toggleMicrophone()} />
          <CallControl name={mediaState?.speakerMuted ? "speakerOff" : "speaker"} aria-pressed={Boolean(mediaState?.speakerMuted)}
            label={mediaState?.speakerMuted ? "Unmute speaker" : "Mute speaker"}
            disabled={!mediaState} onClick={() => audio.current?.toggleSpeaker()} />
          {!!audit && <CallControl name="chat" label={showChat ? "Hide quick chat" : newGuidance ? "Open quick chat (new guidance)" : "Open quick chat"}
            aria-controls="call-quick-chat" aria-expanded={showChat} badge={!showChat && newGuidance} onClick={() => setShowChat(value => !value)} />}
          <CallControl name="settings" label={showAudio ? "Hide audio settings" : "Audio settings"}
            aria-controls={showAudio ? "in-call-audio-settings" : undefined} aria-expanded={showAudio}
            onClick={() => setShowAudio(value => !value)} />
          {document.fullscreenEnabled && <CallControl name={fullscreen ? "minimize" : "fullscreen"}
            label={fullscreen ? "Exit full screen" : "Full screen"} onClick={() => {
              const change = fullscreen ? document.exitFullscreen() : callPanel.current?.requestFullscreen();
              void change?.catch(error => setError(audioError(error)));
            }} />}
          <CallControl name="end" label="End call" className="callHangup" disabled={!call.can_end || working}
            onClick={() => callAction("end")} />
        </div>
      </footer>
    </section>}
  </>;
}
