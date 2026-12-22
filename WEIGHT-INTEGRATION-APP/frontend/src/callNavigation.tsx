import { lazy, Suspense, useState } from "react";

const LiveCalling = lazy(() => import("./LiveCalling"));

export function useCallingNavigation(enabled: boolean) {
  const [open, setOpen] = useState(false);
  const [incoming, setIncoming] = useState(false);
  return {
    open: enabled && open,
    incoming: enabled && incoming,
    button: enabled && (
      <button className="headerLink callNavButton" aria-expanded={open} onClick={() => setOpen(value => !value)}>
        <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
          <rect x="2.5" y="5.5" width="13" height="13" rx="2.5" /><path d="m15.5 10 5.4-3v10l-5.4-3" strokeLinejoin="round" />
        </svg>
        Live Video Calling{incoming && <span className="callBadge" aria-label="Incoming call" />}
      </button>
    ),
    view: enabled && (
      <Suspense fallback={open ? <p role="status">Loading live calling…</p> : null}>
        <LiveCalling open={open} navigate={setOpen} onIncoming={setIncoming} />
      </Suspense>
    ),
  };
}
