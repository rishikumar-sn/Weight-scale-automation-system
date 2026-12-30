export type AuditInboxMessage = {
  id: string;
  sender_name?: string | null;
  template_id?: string | null;
  language: "en" | "ta" | "hi";
  content: string;
};

export function mountAuditInbox(
  container: HTMLElement,
  options: { list: () => Promise<AuditInboxMessage[]> },
): () => void;
