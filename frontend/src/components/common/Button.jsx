import { LoaderCircle } from "lucide-react";

export function Button({
  variant = "primary",
  fullWidth = false,
  loading = false,
  icon: Icon,
  children,
  disabled,
  className = "",
  type = "button",
  ...props
}) {
  const baseClass =
    variant === "secondary" ? "secondary-button" : "primary-button";
  const classes = [baseClass, fullWidth ? "full-button" : "", className]
    .filter(Boolean)
    .join(" ");

  return (
    <button
      type={type}
      className={classes}
      disabled={disabled || loading}
      {...props}
    >
      {loading ? (
        <LoaderCircle className="spin" size={16} />
      ) : Icon ? (
        <Icon size={16} />
      ) : null}
      {children}
    </button>
  );
}
