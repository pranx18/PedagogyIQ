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

test("lesson chat preserves code blocks and renders learner text as escaped Markdown", async () => {
  const filename = path.resolve("src/components/Lesson.jsx");
  const source = await readFile(filename, "utf8");
  const transformed = transformSync(source, { loader: "jsx", format: "esm", jsx: "automatic" }).code
    .replaceAll('from "react"', `from "${pathToFileURL(require.resolve("react")).href}"`)
    .replaceAll('from "react/jsx-runtime"', `from "${pathToFileURL(require.resolve("react/jsx-runtime")).href}"`)
    .replaceAll('from "./ProjectGenerationFailure.js"', `from "${pathToFileURL(path.resolve("src/components/ProjectGenerationFailure.js")).href}"`);
  const { MarkdownLesson } = await import(`data:text/javascript;base64,${Buffer.from(transformed).toString("base64")}`);
  const markup = renderToStaticMarkup(React.createElement(MarkdownLesson, {
    content: "```python\n# keep this comment inside the example\nprint(2)\n```\n\n<script>alert(1)</script>",
    title: "Arrays",
  }));

  assert.match(markup, /<pre[^>]*><code># keep this comment inside the example\nprint\(2\)<\/code><\/pre>/);
  assert.match(markup, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
  assert.doesNotMatch(markup, /<script>/);
});
