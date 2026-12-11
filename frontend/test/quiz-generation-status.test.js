import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { transformSync } from "esbuild";

const require = createRequire(import.meta.url);
let QuizScreen;

test.before(async () => {
  const filename = path.resolve("src/components/QuizScreen.jsx");
  const source = await readFile(filename, "utf8");
  const transformed = transformSync(source, { loader: "jsx", format: "esm", jsx: "automatic" }).code
    .replaceAll('from "react"', `from "${pathToFileURL(require.resolve("react")).href}"`)
    .replaceAll('from "react/jsx-runtime"', `from "${pathToFileURL(require.resolve("react/jsx-runtime")).href}"`);
  ({ default: QuizScreen } = await import(`data:text/javascript;base64,${Buffer.from(transformed).toString("base64")}`));
});

const baseProps = {
  quiz: [], onBackToMaterial: () => {}, onRetry: () => {}, index: 0, answers: {},
  satisfaction: 4, onIndexChange: () => {}, onAnswersChange: () => {},
  onSatisfactionChange: () => {}, onComplete: () => {},
};

test("quiz screen shows preparation progress while generation is pending", () => {
  const markup = renderToStaticMarkup(React.createElement(QuizScreen, {
    ...baseProps, status: "generating", generationNotice: "Preparing your quiz... 2 of 4 questions ready.",
  }));
  assert.match(markup, /Preparing your quiz/);
  assert.match(markup, /2 of 4 questions ready/);
});

test("Google data-use notice appears only after a Gemini quiz request is recorded", () => {
  const localMarkup = renderToStaticMarkup(React.createElement(QuizScreen, {
    ...baseProps, status: "generating", geminiUsed: false,
  }));
  const geminiMarkup = renderToStaticMarkup(React.createElement(QuizScreen, {
    ...baseProps, status: "generating", geminiUsed: true,
  }));
  assert.doesNotMatch(localMarkup, /Your study material is sent to Google to build the quiz\./);
  assert.match(geminiMarkup, /Your study material is sent to Google to build the quiz\./);
});

test("quiz questions stay unavailable until the background generation is ready", () => {
  const markup = renderToStaticMarkup(React.createElement(QuizScreen, {
    ...baseProps, status: "generating", generationNotice: "Preparing your quiz... 1 of 4 questions ready.",
    quiz: [{ id: 1, question: "Partial question", options: ["A", "B", "C", "D"] }],
  }));
  assert.match(markup, /1 of 4 questions ready/);
  assert.doesNotMatch(markup, /Partial question/);
});

test("quiz screen exposes Retry after generation fails", () => {
  const markup = renderToStaticMarkup(React.createElement(QuizScreen, {
    ...baseProps, status: "failed", generationNotice: "Quiz preparation failed. Please retry.",
  }));
  assert.match(markup, /Quiz preparation failed/);
  assert.match(markup, />Retry<\/button>/);
});
