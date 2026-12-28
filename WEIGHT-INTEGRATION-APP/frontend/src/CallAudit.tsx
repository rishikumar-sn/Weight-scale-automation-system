import { useEffect, useRef, useState } from "react";
import { tone } from "./CallAudioSettings";
import { outputTo } from "./callAudio";
import templates from "./auditInstructions.json";

export type AuditLanguage = "en" | "ta" | "hi";
type MessageState = "DELIVERED" | "ACKNOWLEDGED";
type AuditMessage = {
  id: string;
  sender_name?: string;
  template_id?: string;
  language: AuditLanguage;
  content: string;
  status: "SENT" | MessageState;
};

export type AuditView = {
  language: AuditLanguage;
  weight: {
    connected: boolean;
    weight_g?: string;
    stable?: boolean | null;
    status?: string;
  };
  messages: AuditMessage[];
  activity: string;
  network_error: boolean;
};

export type AuditRequest = <T>(path: string, body?: object) => Promise<T>;

export function InstructionLanguage({ language, save }: {
  language: AuditLanguage;
  save: (value: AuditLanguage) => void;
}) {
  return <label className="auditLanguage">Instruction language
    <select value={language} onChange={event => save(event.target.value as AuditLanguage)}>
      <option value="en">English</option>
      <option value="ta">தமிழ்</option>
      <option value="hi">हिन्दी</option>
    </select>
  </label>;
}

function instruction(message: AuditMessage, language: AuditLanguage) {
  const template = message.template_id && templates.find(entry => entry[message.language] === message.content);
  return template ? { text: template[language], language } : { text: message.content, language: message.language };
}

export default function CallAudit({ callId, view, active, request, output, speakerMuted }: {
  callId: string;
  view: AuditView;
  active: boolean;
  request: AuditRequest;
  output: string;
  speakerMuted: boolean;
}) {
  const played = useRef(new Set<string>());
  const delivering = useRef(new Set<string>());
  const delivered = useRef(new Set<string>());
  const audio = useRef<ReturnType<typeof tone> | null>(null);
  const [acknowledging, setAcknowledging] = useState(false);
  const [error, setError] = useState("");
  const pending = view.messages.filter(message => message.status !== "ACKNOWLEDGED");
  useEffect(() => () => {
    audio.current?.element.pause();
    audio.current?.dispose();
  }, []);

  useEffect(() => {
    if (!active) return;
    // Wait for paint so delivery refers to instructions visible in the operator UI.
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => {
        for (const message of view.messages) {
          if (message.status !== "SENT") continue;
          if (!played.current.has(message.id)) {
            played.current.add(message.id);
            if (!speakerMuted) {
              audio.current?.element.pause();
              audio.current?.dispose();
              const notice = tone();
              notice.element.volume = 0.35;
              audio.current = notice;
              void outputTo(notice.element, output).catch(() => {}).then(() => {
                if (audio.current === notice) return notice.element.play();
              }).catch(() => {});
            }
          }
          if (delivering.current.has(message.id) || delivered.current.has(message.id)) continue;
          delivering.current.add(message.id);
          void request(`/${callId}/messages/${message.id}/ack`, { status: "DELIVERED" })
            .then(() => delivered.current.add(message.id))
            .catch(() => {})
            .finally(() => delivering.current.delete(message.id));
        }
      });
    });
    return () => cancelAnimationFrame(frame);
  }, [active, callId, output, request, speakerMuted, view.messages]);

  async function acknowledge(message: AuditMessage) {
    setAcknowledging(true);
    setError("");
    const path = `/${callId}/messages/${message.id}/ack`;
    try {
      if (message.status === "SENT" && !delivered.current.has(message.id)) {
        await request(path, { status: "DELIVERED" });
        delivered.current.add(message.id);
      }
      await request(path, { status: "ACKNOWLEDGED" });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not acknowledge the instruction.");
    } finally {
      setAcknowledging(false);
    }
  }

  const weight = view.weight;
  return <section className="callAudit" aria-label="Remote audit">
    <div className="auditWeight">
      <strong>Scale weight</strong>
      <output>{weight.connected ? `${weight.weight_g} g` : "—"}</output>
      <span>{weight.connected ? weight.stable === true ? "Stable" : weight.stable === false
        ? "Unstable" : "Stability unavailable" : weight.status || "No current reading"}</span>
    </div>
    <p className="auditActivity" role="status">{view.network_error ? "Waiting for LOS reconnection"
      : view.activity || "Waiting for the auditor"}</p>
    <div className="auditInstructions" aria-live="polite">{pending.map(message => {
      const item = instruction(message, view.language);
      return <div className="auditInstruction" key={message.id}>
        <span>Instruction from {message.sender_name || "the auditor"}</span>
        <strong lang={item.language}>{item.text}</strong>
        <button className="primary" disabled={!active || acknowledging} onClick={() => void acknowledge(message)}>
          {acknowledging ? "Acknowledging…" : "Acknowledge"}
        </button>
      </div>;
    })}</div>
    {error && <p className="callError" role="alert">{error}</p>}
    {view.messages.length > 0 && <details className="auditHistory">
      <summary>Instruction history</summary>
      <ul>{view.messages.map(message => {
        const item = instruction(message, view.language);
        return <li key={message.id}><span lang={item.language}>{item.text}</span>
          {message.status === "ACKNOWLEDGED" && <small>Acknowledged</small>}</li>;
      })}</ul>
    </details>}
  </section>;
}
