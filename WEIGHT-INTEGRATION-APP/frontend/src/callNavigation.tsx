import { lazy, Suspense, useCallback, useRef, useState } from "react";

import { IconButton } from "./UiControls";

const LiveCalling = lazy(() => import("./LiveCalling"));

export function useCallingNavigation(enabled: boolean, returnLabel = "Back to capture") {
  const [open, setOpen] = useState(false);
  const [incoming, setIncoming] = useState(false);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const navigate = useCallback((value: boolean) => {
    setOpen(value);
    if (!value) buttonRef.current?.focus();
  }, []);
  return {
    open: enabled && open,
    incoming: enabled && incoming,
    button: enabled && (
      <IconButton ref={buttonRef} name="video" label={incoming ? "Live Video Calling (incoming call)" : "Live Video Calling"}
        className="topbarTool callNavButton" aria-expanded={open} onClick={() => setOpen(value => !value)}>
        {incoming && <span className="callBadge" aria-hidden="true" />}
      </IconButton>
    ),
    view: enabled && (
      <Suspense fallback={open ? <p role="status">Loading live calling…</p> : null}>
        <LiveCalling open={open} returnLabel={returnLabel} onIncoming={setIncoming} navigate={navigate} />
      </Suspense>
    ),
  };
}
