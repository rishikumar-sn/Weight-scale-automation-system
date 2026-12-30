import { useEffect, useEffectEvent, useRef } from "react";
import { tone } from "./CallAudioSettings";
import { outputTo } from "./callAudio";
import { CallControl } from "./CallControls";
import { Icon } from "./UiControls";
import { mountAuditInbox } from "./remote-audit-inbox.js";
import type { AuditInboxMessage } from "./remote-audit-inbox.js";
import templates from "./auditInstructions.json";

export type AuditLanguage = "en" | "ta" | "hi";
export type AuditView = {
  language: AuditLanguage;
  weight: {
    connected: boolean;
    weight_g?: string;
    stable?: boolean | null;
    status?: string;
  };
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

function instruction(message: AuditInboxMessage, language: AuditLanguage) {
  const template = message.template_id && templates.find(entry => entry[message.language] === message.content);
  return template ? { ...message, content: template[language], language } : message;
}

export default function CallAudit({ callId, view, visible, close, onUnread, request, output, speakerMuted }: {
  callId: string;
  view: AuditView;
  visible: boolean;
  close: () => void;
  onUnread: (unread: boolean) => void;
  request: AuditRequest;
  output: string;
  speakerMuted: boolean;
}) {
  const seen = useRef(new Set<string>());
  const audio = useRef<ReturnType<typeof tone> | null>(null);
  const conversation = useRef<HTMLDivElement>(null);

  const prepareMessages = useEffectEvent((messages: AuditInboxMessage[]) => {
    const incoming = messages.some(message => !seen.current.has(message.id));
    for (const message of messages) seen.current.add(message.id);
    if (incoming) {
      if (!visible) onUnread(true);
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
    return messages.map(message => instruction(message, view.language));
  });

  useEffect(() => {
    if (!conversation.current) return;
    let disposed = false;
    const unmount = mountAuditInbox(conversation.current, {
      async list() {
        const messages = await request<AuditInboxMessage[]>(`/${callId}/messages`);
        return disposed ? [] : prepareMessages(messages);
      },
    });
    return () => {
      disposed = true;
      unmount();
      audio.current?.element.pause();
      audio.current?.dispose();
      audio.current = null;
    };
  }, [callId, request]);

  useEffect(() => {
    const list = conversation.current;
    if (visible && list) {
      list.scrollTop = list.scrollHeight;
      onUnread(false);
    }
  }, [visible, onUnread]);

  return <aside id="call-quick-chat" className="callAudit" aria-labelledby="call-chat-title" hidden={!visible}>
    <header className="callChatHeader">
      <div>
        <h3 id="call-chat-title"><Icon name="chat" /> Quick chat</h3>
        <p>Guidance from your auditor</p>
      </div>
      <CallControl name="close" label="Close quick chat" className="callChatClose" onClick={close} />
    </header>
    <div className="auditInstructions" role="log" aria-label="Auditor guidance" tabIndex={0} ref={conversation} />
  </aside>;
}
