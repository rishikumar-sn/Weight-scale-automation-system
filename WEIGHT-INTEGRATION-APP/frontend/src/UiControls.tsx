import type { AnchorHTMLAttributes, ComponentPropsWithRef } from "react";

const icons = {
  back: "M20 12H4m7-7-7 7 7 7",
  forward: "M4 12h16m-7-7 7 7-7 7",
  reports: "M6 3h8l4 4v14H6ZM14 3v5h4M9 12h6m-6 4h6",
  power: "M12 3v9m5-7a8 8 0 1 1-10 0",
  history: "M3 12a9 9 0 1 1 2.6 6.4M3 5v7h7m2-5v5l3 2",
  reconnect: "M20 5v6h-6M20 11a8 8 0 1 0-2 7",
  capture: "M3 7h4l2-3h6l2 3h4v13H3Zm13 6a4 4 0 1 0-8 0 4 4 0 1 0 8 0Z",
  check: "m5 12 4 4L19 6",
  trash: "M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  play: "m8 5 12 7-12 7Z",
  gear: "m9.5 3-.6 2.4-2 .9-2.2-.7-2 3.4 1.7 1.8v2.4L2.7 15l2 3.4 2.2-.7 2 .9.6 2.4h4.9l.6-2.4 2-.9 2.2.7 2-3.4-1.7-1.8v-2.4l1.7-1.8-2-3.4-2.2.7-2-.9-.6-2.4ZM15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0Z",
  video: "M14 10l6-4v12l-6-4M4 6h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2Z",
  mic: "M9 5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0ZM5 10v1a7 7 0 0 0 14 0v-1m-7 8v4m-3 0h6",
  micOff: "m3 3 18 18M9 9v2a3 3 0 0 0 4.8 2.4M9 5a3 3 0 0 1 6 0v5M5 10v1a7 7 0 0 0 12 4.9M19 10v1a7 7 0 0 1-.3 2M12 18v4m-3 0h6",
  speaker: "M3 9h4l5-4v14l-5-4H3Zm12 0a4 4 0 0 1 0 6m3-9a8 8 0 0 1 0 12",
  speakerOff: "M3 9h4l5-4v14l-5-4H3Zm13 0 6 6m0-6-6 6",
  chat: "M4 4h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-6 4v-4a2 2 0 0 1-1-2V6a2 2 0 0 1 2-2Zm3 5h10M7 13h7",
  settings: "M4 7h6m4 0h6M4 17h10m4 0h2M10 7a2 2 0 1 0 4 0 2 2 0 0 0-4 0Zm4 10a2 2 0 1 0 4 0 2 2 0 0 0-4 0Z",
  fullscreen: "M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6",
  minimize: "M3 9h6V3m12 6h-6V3M9 21v-6H3m12 6v-6h6",
  end: "M3.4 14.9 2 13.5c-.8-.8-.8-2.1 0-2.9a15 15 0 0 1 20 0c.8.8.8 2.1 0 2.9l-1.4 1.4a1.5 1.5 0 0 1-1.8.2l-3-1.7a1.5 1.5 0 0 1-.8-1.3V11a13 13 0 0 0-6 0v1.1c0 .5-.3 1-.8 1.3l-3 1.7a1.5 1.5 0 0 1-1.8-.2Z",
  close: "m6 6 12 12M18 6 6 18",
  signal: "M4 20v-3m5 3v-7m5 7V9m5 11V4",
  scale: "M12 3v17m-5 0h10M4 7h16M5 7l-3 7h6L5 7Zm14 0-3 7h6l-3-7Z",
};

export type IconName = keyof typeof icons;

export function Icon({ name }: { name: IconName }) {
  return <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={icons[name]} />
  </svg>;
}

type IconActionProps = { name: IconName; label: string };

export function IconButton({ name, label, className = "", children, ...props }: ComponentPropsWithRef<"button"> & IconActionProps) {
  return <button type="button" className={`iconButton ${className}`} aria-label={label} title={label} {...props}>
    <Icon name={name} />{children}
  </button>;
}

export function IconLink({ name, label, className = "", ...props }: AnchorHTMLAttributes<HTMLAnchorElement> & IconActionProps) {
  return <a className={`iconButton ${className}`} aria-label={label} title={label} {...props}><Icon name={name} /></a>;
}

export type StatusTone = "neutral" | "success" | "warning" | "danger" | "working";

export function StatusLabel({ children, tone = "neutral", title }: {
  children: string;
  tone?: StatusTone;
  title?: string;
}) {
  return <span className="statusLabel" data-tone={tone} title={title}><span className="indicatorLight" aria-hidden="true" />{children}</span>;
}
