import { useEffect, useRef, useState } from "react";
import { audioError, openMicrophone, outputTo } from "./callAudio";
import type { AudioElement, AudioSelection } from "./callAudio";

export function speakerSelectionSupported() {
  return "setSinkId" in HTMLMediaElement.prototype;
}

export function tone() {
  const rate = 16000;
  const duration = 0.45;
  const samples = rate * duration;
  const buffer = new ArrayBuffer(44 + samples * 2);
  const view = new DataView(buffer);
  const text = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) view.setUint8(offset + i, value.charCodeAt(i));
  };
  text(0, "RIFF");
  view.setUint32(4, buffer.byteLength - 8, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples * 2, true);
  for (let i = 0; i < samples; i += 1) {
    const t = i / rate;
    const envelope = Math.min(1, t * 80, (duration - t) * 24);
    view.setInt16(44 + i * 2, envelope * 3600 * Math.sin(2 * Math.PI * (t < .2 ? 440 : 620) * t), true);
  }
  const url = URL.createObjectURL(new Blob([buffer], { type: "audio/wav" }));
  return { element: new Audio(url) as AudioElement, dispose: () => URL.revokeObjectURL(url) };
}

type Props = {
  selection: AudioSelection;
  select: (value: AudioSelection) => void;
  devices: MediaDeviceInfo[];
  refresh: () => Promise<MediaDeviceInfo[]>;
  microphone: string;
  setMicrophone: (value: string) => void;
  active: boolean;
  level: number;
};

export default function CallAudioSettings(props: Props) {
  const { selection, select, devices, refresh, microphone, setMicrophone, active } = props;
  const [notice, setNotice] = useState("");
  const [level, setLevel] = useState(0);
  const [testing, setTesting] = useState(false);
  const stop = useRef<(() => void) | null>(null);
  const mounted = useRef(false);
  const speaker = useRef<ReturnType<typeof tone> | null>(null);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      stop.current?.();
      speaker.current?.element.pause();
      speaker.current?.dispose();
      speaker.current = null;
    };
  }, []);
  useEffect(() => {
    if (active) stop.current?.();
  }, [active]);

  async function testMicrophone() {
    stop.current?.();
    setNotice("");
    setTesting(true);
    let stream: MediaStream | undefined;
    let context: AudioContext | undefined;
    let timer: number | undefined;
    let timeout: number | undefined;
    let cancelled = false;
    const finish = () => {
      cancelled = true;
      stream?.getTracks().forEach(track => track.stop());
      void context?.close().catch(() => undefined);
      window.clearInterval(timer);
      window.clearTimeout(timeout);
      if (mounted.current) {
        setTesting(false);
        setLevel(0);
      }
    };
    stop.current = finish;
    try {
      context = new AudioContext();
      void context.resume().catch(() => undefined);
      stream = await openMicrophone(selection.microphone);
      if (cancelled) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      setMicrophone("Microphone ready");
      await refresh();
      if (cancelled) return;
      const analyser = context.createAnalyser();
      context.createMediaStreamSource(stream).connect(analyser);
      const data = new Uint8Array(analyser.fftSize);
      timer = window.setInterval(() => {
        analyser.getByteTimeDomainData(data);
        const rms = Math.sqrt(data.reduce((sum, value) => sum + ((value - 128) / 128) ** 2, 0) / data.length);
        setLevel(Math.min(1, rms * 5));
      }, 85);
      timeout = window.setTimeout(finish, 8000);
      stream.getAudioTracks()[0]?.addEventListener("ended", () => {
        finish();
        if (mounted.current) setNotice("The test microphone was disconnected.");
      }, { once: true });
    } catch (error) {
      if (!cancelled && mounted.current) {
        setNotice(audioError(error));
        setMicrophone("Microphone needs attention");
      }
      if (!cancelled) finish();
    }
  }

  async function testSpeaker() {
    setNotice("");
    speaker.current?.element.pause();
    speaker.current?.dispose();
    const test = tone();
    speaker.current = test;
    try {
      await outputTo(test.element, selection.speaker);
      if (speaker.current === test) await test.element.play();
    } catch {
      if (mounted.current) setNotice("The speaker test could not play. Check your browser’s sound settings.");
    }
  }

  return (
    <section className="callAudioSettings" aria-label="Audio settings">
      <h3>Audio settings</h3>
      <label>Microphone
        <select value={selection.microphone} onChange={e => { stop.current?.(); select({ ...selection, microphone: e.target.value }); }}>
          <option value="">System default</option>
          {devices.filter(device => device.kind === "audioinput" && device.deviceId && device.deviceId !== "default").map((device, index) => (
            <option key={device.deviceId} value={device.deviceId}>{device.label || `Microphone ${index + 1}`}</option>
          ))}
        </select>
      </label>
      <label>Speaker
        {speakerSelectionSupported() ? (
          <select value={selection.speaker} onChange={e => select({ ...selection, speaker: e.target.value })}>
            <option value="">System default</option>
            {devices.filter(device => device.kind === "audiooutput" && device.deviceId && device.deviceId !== "default").map((device, index) => (
              <option key={device.deviceId} value={device.deviceId}>{device.label || `Speaker ${index + 1}`}</option>
            ))}
          </select>
        ) : <span>System default</span>}
      </label>
      <label>Microphone level <meter min="0" max="1" value={active ? props.level : level} /></label>
      <p role="status">{microphone}</p>
      <div className="callActions">
        {!active && <button title={testing ? "Stop the microphone test" : "Test the selected microphone"} className="secondary" onClick={() => testing ? stop.current?.() : void testMicrophone()}>
          {testing ? "Stop microphone test" : "Test microphone"}
        </button>}
        <button title="Play a test tone on the selected speaker" className="secondary" onClick={() => void testSpeaker()}>Test speaker</button>
      </div>
      {notice && <p role="alert">{notice}</p>}
    </section>
  );
}
