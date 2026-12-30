import type { ButtonHTMLAttributes } from "react";
import { Icon } from "./UiControls";
import type { IconName } from "./UiControls";

export function CallControl({ name, label, className = "", badge, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & {
  name: IconName;
  label: string;
  badge?: boolean;
}) {
  return <button type="button" className={`callIconButton ${className}`} aria-label={label} data-hint={label} {...props}>
    <Icon name={name} />
    {badge && <span className="callControlBadge" aria-hidden="true" />}
  </button>;
}
