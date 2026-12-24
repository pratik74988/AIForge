import { LoaderCircle } from "lucide-react";

export function LoadingState({ message = "Loading..." }) {
  return (
    <div className="loading-inline">
      <LoaderCircle className="spin" size={16} />
      <span>{message}</span>
    </div>
  );
}
