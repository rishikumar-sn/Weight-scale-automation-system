const POLL_INTERVAL_MS = 1500;

function createBubble(document) {
  const bubble = document.createElement("article");
  bubble.className = "auditInstruction";
  const sender = document.createElement("div");
  sender.className = "auditSender";
  const content = document.createElement("p");
  bubble.append(sender, content);
  return { bubble, sender, content };
}

export function mountAuditInbox(container, { list }) {
  const { ownerDocument } = container;
  const entries = new Map();
  const empty = ownerDocument.createElement("div");
  empty.className = "callChatEmpty";
  empty.textContent = "Guidance will appear here.";
  container.replaceChildren(empty);
  let disposed = false;
  let timer;

  function render(messages) {
    if (messages.length === 0 && entries.size === 0) return;
    const follow = container.scrollHeight - container.clientHeight - container.scrollTop < 40;
    const ids = new Set(messages.map(message => message.id));
    for (const [id, entry] of entries) {
      if (ids.has(id)) continue;
      entry.bubble.remove();
      entries.delete(id);
    }
    if (messages.length === 0) {
      container.append(empty);
      return;
    }

    empty.remove();
    let position = container.firstChild;
    for (const message of messages) {
      let entry = entries.get(message.id);
      if (!entry) {
        entry = createBubble(ownerDocument);
        entries.set(message.id, entry);
      }
      const sender = message.sender_name || "Auditor";
      if (entry.sender.textContent !== sender) entry.sender.textContent = sender;
      if (entry.content.textContent !== message.content) entry.content.textContent = message.content;
      entry.content.lang = message.language;
      if (entry.bubble !== position) container.insertBefore(entry.bubble, position);
      position = entry.bubble.nextSibling;
    }
    if (follow) container.scrollTop = container.scrollHeight;
  }

  async function poll() {
    try {
      const messages = await list();
      if (!disposed) render(messages);
    } catch {
      // Keep the last successful conversation while the station reconnects.
    } finally {
      if (!disposed) timer = setTimeout(poll, POLL_INTERVAL_MS);
    }
  }

  void poll();
  return () => {
    disposed = true;
    clearTimeout(timer);
    container.replaceChildren();
  };
}
