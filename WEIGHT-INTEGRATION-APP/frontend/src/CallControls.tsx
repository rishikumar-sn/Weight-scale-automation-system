import type { ButtonHTMLAttributes } from "react";

const icons = {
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

export function CallGlyph({ name }: { name: keyof typeof icons }) {
  return <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={icons[name]} />
  </svg>;
}

export function CallControl({ name, label, className = "", badge, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & {
  name: keyof typeof icons;
  label: string;
  badge?: boolean;
}) {
  return <button type="button" className={`callIconButton ${className}`} aria-label={label} data-hint={label} {...props}>
    <CallGlyph name={name} />
    {badge && <span className="callControlBadge" aria-hidden="true" />}
  </button>;
}
