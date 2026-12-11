import React from "react";

export const PROJECT_GENERATION_FAILURE_MESSAGE = "Couldn't build exercises from this material this time. Try again.";

export default function ProjectGenerationFailure({ onRetry, busy = false }) {
  return React.createElement(
    "div",
    { className: "project-generation-error", role: "alert" },
    React.createElement("p", null, PROJECT_GENERATION_FAILURE_MESSAGE),
    React.createElement("button", { className: "btn secondary", type: "button", onClick: onRetry, disabled: busy }, busy ? "Retrying…" : "Retry")
  );
}
