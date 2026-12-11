import assert from "node:assert/strict";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ProjectGenerationFailure, { PROJECT_GENERATION_FAILURE_MESSAGE } from "../src/components/ProjectGenerationFailure.js";

test("project exercise failure shows a friendly message and a working Retry button", () => {
  let retried = false;
  const element = ProjectGenerationFailure({ onRetry: () => { retried = true; } });
  const markup = renderToStaticMarkup(element);

  const [message, button] = React.Children.toArray(element.props.children);
  assert.equal(message.props.children, PROJECT_GENERATION_FAILURE_MESSAGE);
  assert.match(markup, /Retry<\/button>/);
  button.props.onClick();
  assert.equal(retried, true);
});
