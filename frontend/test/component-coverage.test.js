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
const components = new Map();
const reactUrl = pathToFileURL(require.resolve("react")).href;
const jsxRuntimeUrl = pathToFileURL(require.resolve("react/jsx-runtime")).href;

async function loadComponent(filename) {
  if (components.has(filename)) return components.get(filename);
  const absolutePath = path.resolve("src/components", filename);
  const source = await readFile(absolutePath, "utf8");
  let transformed = transformSync(source, { loader: "jsx", format: "esm", jsx: "automatic" }).code
    .replaceAll('from "react"', `from "${reactUrl}"`)
    .replaceAll('from "react/jsx-runtime"', `from "${jsxRuntimeUrl}"`);
  if (filename === "Lesson.jsx") {
    transformed = transformed.replaceAll(
      'from "./ProjectGenerationFailure.js"',
      `from "${pathToFileURL(path.resolve("src/components/ProjectGenerationFailure.js")).href}"`,
    );
  }
  const loaded = await import(`data:text/javascript;base64,${Buffer.from(transformed).toString("base64")}`);
  components.set(filename, loaded);
  return loaded;
}

function findElement(node, predicate) {
  if (Array.isArray(node)) {
    for (const child of node) {
      const match = findElement(child, predicate);
      if (match) return match;
    }
    return null;
  }
  if (!React.isValidElement(node)) return null;
  if (predicate(node)) return node;
  return findElement(node.props.children, predicate);
}

function findAll(node, predicate, matches = []) {
  if (Array.isArray(node)) {
    for (const child of node) findAll(child, predicate, matches);
    return matches;
  }
  if (!React.isValidElement(node)) return matches;
  if (predicate(node)) matches.push(node);
  findAll(node.props.children, predicate, matches);
  return matches;
}

function markup(Component, props) {
  return renderToStaticMarkup(React.createElement(Component, props));
}

test("Welcome renders the supplied learner name and introduction", async () => {
  const { default: Welcome } = await loadComponent("Welcome.jsx");
  const html = markup(Welcome, { name: "Riya", onNameChange() {}, onStart() {} });
  assert.match(html, /Learn in the way that fits/);
  assert.match(html, /id="studentName"[^>]*value="Riya"/);
});

test("Welcome forwards a changed name and permits an empty optional name", async () => {
  const { default: Welcome } = await loadComponent("Welcome.jsx");
  let changed;
  let started;
  const tree = Welcome({ name: "", onNameChange: value => { changed = value; }, onStart: value => { started = value; } });
  findElement(tree, node => node.type === "input").props.onChange({ target: { value: "Asha" } });
  findElement(tree, node => node.type === "button").props.onClick();
  assert.equal(changed, "Asha");
  assert.equal(started, "");
});

test("ILSQuiz shows progress, question text, and the saved choice", async () => {
  const { default: ILSQuiz } = await loadComponent("ILSQuiz.jsx");
  const html = markup(ILSQuiz, {
    questions: [{ id: 2, dimension: "SI", text: "Which do you prefer?", a: "Facts", b: "Patterns" }],
    index: 0, answers: { 2: "b" }, onIndexChange() {}, onAnswersChange() {}, onComplete() {},
  });
  assert.match(html, /Question 1 of 1/);
  assert.match(html, /Which do you prefer\?/);
  assert.match(html, /choice selected/);
  assert.match(html, /disabled=""/);
});

test("ILSQuiz normalizes the final B answer to binary one", async () => {
  const { default: ILSQuiz } = await loadComponent("ILSQuiz.jsx");
  const previousTimeout = globalThis.setTimeout;
  const scheduled = [];
  globalThis.setTimeout = (callback, delay) => { scheduled.push({ callback, delay }); return 0; };
  try {
    let changed;
    let completed;
    const questions = [{ id: 1, dimension: "AR", text: "Q1", a: "A", b: "B" }, { id: 2, dimension: "SI", text: "Q2", a: "A", b: "B" }];
    const tree = ILSQuiz({ questions, index: 1, answers: { 1: "a" }, onIndexChange() {}, onAnswersChange: value => { changed = value; }, onComplete: value => { completed = value; } });
    findAll(tree, node => node.type === "button")[1].props.onClick();
    assert.deepEqual(changed, { 1: "a", 2: "b" });
    scheduled.find(item => item.delay === 250).callback();
    assert.deepEqual(completed, [0, 1]);
  } finally {
    globalThis.setTimeout = previousTimeout;
  }
});

test("ProfilePage renders four dimensions and marks the first recommendation", async () => {
  const { default: ProfilePage } = await loadComponent("ProfilePage.jsx");
  const html = markup(ProfilePage, {
    profile: {
      dimensions: { AR: { dominant: "Active", strength: "Strong", normalized: 1 }, SI: { dominant: "Sensing", normalized: 0.4 } },
      recommended_styles: ["Project Method", { name: "Lecture" }],
    }, onContinue() {},
  });
  assert.equal((html.match(/aria-label="(?:Active|Sensing|Visual|Sequential) to/g) || []).length, 4);
  assert.match(html, /Project Method · Top match/);
  assert.match(html, /Lecture/);
});

test("ProfilePage clamps out-of-range scores and shows an empty-recommendation fallback", async () => {
  const { default: ProfilePage } = await loadComponent("ProfilePage.jsx");
  const html = markup(ProfilePage, { profile: { dimensions: { AR: { normalized: 4 } }, recommended_styles: [] }, onContinue() {} });
  assert.match(html, /left:0%/);
  assert.match(html, /Recommendations will appear after the ILS assessment/);
  assert.match(html, /Preference · 1\.00/);
});

test("SubjectPick lists all learning domains and marks the selected subject", async () => {
  const { default: SubjectPick } = await loadComponent("SubjectPick.jsx");
  const html = markup(SubjectPick, { subject: "Machine Learning", onSubjectChange() {}, onContinue() {} });
  assert.match(html, /Python Programming/);
  assert.match(html, /class="choice selected">Machine Learning/);
  assert.match(html, /Data Structures/);
});

test("SubjectPick forwards a domain choice and continue action", async () => {
  const { default: SubjectPick } = await loadComponent("SubjectPick.jsx");
  let chosen;
  let continued;
  const tree = SubjectPick({ subject: "Python Programming", onSubjectChange: value => { chosen = value; }, onContinue: value => { continued = value; } });
  findElement(tree, node => node.type === "button" && node.props.children === "Data Structures").props.onClick();
  findAll(tree, node => node.type === "button").at(-1).props.onClick();
  assert.equal(chosen, "Data Structures");
  assert.equal(continued, "Python Programming");
});

test("KnowledgeGraph shows mastery status and prerequisite edges", async () => {
  const { default: KnowledgeGraph } = await loadComponent("KnowledgeGraph.jsx");
  const html = markup(KnowledgeGraph, {
    topic: "Loops", data: {
      learning_path: ["Variables", "Loops"],
      nodes: [{ id: "Variables", label: "Variables", mastery: 0.8 }, { id: "Loops", label: "Loops", mastery: 0.2 }],
      edges: [{ source: "Variables", target: "Loops" }],
    }, onContinue() {},
  });
  assert.match(html, /Variables\s+→\s+Loops/);
  assert.match(html, /Mastered/);
  assert.match(html, /Ready to learn/);
  assert.match(html, /Variables → Loops/);
});

test("KnowledgeGraph handles absent graph data with topic and edge fallbacks", async () => {
  const { default: KnowledgeGraph } = await loadComponent("KnowledgeGraph.jsx");
  const html = markup(KnowledgeGraph, { topic: "Recursion", onContinue() {} });
  assert.match(html, /Your next concept: <span class="accent">Recursion/);
  assert.match(html, /No prerequisite edges/);
  assert.match(html, /Recursion<\/strong>/);
});

test("RLAgent displays the selected style and recommendation rationale", async () => {
  const { default: RLAgent } = await loadComponent("RLAgent.jsx");
  const html = markup(RLAgent, { data: { style: "Project Method", reason: "Hands-on", explanation: "Build a small deliverable." }, onContinue() {}, onStyleChange() {} });
  assert.match(html, /<option value="Project Method" selected="">Project Method/);
  assert.match(html, /Hands-on/);
  assert.match(html, /Build a small deliverable\./);
});

test("RLAgent forwards a style change and lesson-generation action", async () => {
  const { default: RLAgent } = await loadComponent("RLAgent.jsx");
  let changed;
  let continued = false;
  const tree = RLAgent({ data: { style: "Lecture", reason: "r", explanation: "e" }, onContinue: () => { continued = true; }, onStyleChange: value => { changed = value; } });
  findElement(tree, node => node.type === "select").props.onChange({ target: { value: "Project Method" } });
  findAll(tree, node => node.type === "button")[0].props.onClick();
  assert.equal(changed, "Project Method");
  assert.equal(continued, true);
});

test("Lesson renders Markdown headings, normalized numbered steps, and code", async () => {
  const { MarkdownLesson } = await loadComponent("Lesson.jsx");
  const html = markup(MarkdownLesson, { title: "Arrays", content: "# Arrays\n\n1. 1. **Create** a list\n2. Read `items[0]`\n\n```python\nprint(items)\n```" });
  assert.doesNotMatch(html, /<h1>Arrays<\/h1>/);
  assert.match(html, /<strong>Create<\/strong> a list/);
  assert.match(html, /<code>items\[0\]<\/code>/);
  assert.match(html, /<pre[^>]*><code>print\(items\)<\/code><\/pre>/);
});

test("Lesson setup view shows the material error and retry action", async () => {
  const { default: Lesson } = await loadComponent("Lesson.jsx");
  const html = markup(Lesson, {
    setupOnly: true, topic: "Variables", style: "Project Method", sourceText: "notes", quiz: null,
    generationError: "Could not create exercises", onGenerate() {}, onSourceTextChange() {},
    onContinue() {}, onChat() {},
  });
  assert.match(html, /Study material/);
  assert.match(html, /Couldn&#x27;t build exercises from this material this time/);
  assert.match(html, /Retry/);
  assert.match(html, /Create Coding Projects/);
});

test("QuizScreen shows the selected option and question progress", async () => {
  const { default: QuizScreen } = await loadComponent("QuizScreen.jsx");
  const html = markup(QuizScreen, {
    quiz: [{ id: 1, question: "What stores a value?", options: ["Variable", "Loop"], difficulty_band: "easy", type: "multiple_choice" }],
    status: "ready", index: 0, answers: { 1: 0 }, satisfaction: 4,
    onIndexChange() {}, onAnswersChange() {}, onSatisfactionChange() {}, onComplete() {},
  });
  assert.match(html, /Question 1 of 1/);
  assert.match(html, /What stores a value\?/);
  assert.match(html, /aria-pressed="true"/);
  assert.match(html, /Variable/);
});

test("QuizScreen with no material asks for notes and does not expose retry", async () => {
  const { default: QuizScreen } = await loadComponent("QuizScreen.jsx");
  const html = markup(QuizScreen, { quiz: [], status: "no_material", generationNotice: "No learner-supplied material was found." });
  assert.match(html, /Add your study material/);
  assert.match(html, /Back to material input/);
  assert.doesNotMatch(html, />Retry</);
});

test("Results renders score, mastery, and incorrect-answer evidence", async () => {
  const { default: Results } = await loadComponent("Results.jsx");
  const html = markup(Results, {
    profile: { AR: { label: "Processing", normalized: -1, dominant: "Active" } },
    feedback: {
      quiz_score: 0.75, mastery: 0.5, next_topic: "Loops",
      evaluation: { correct_count: 1, total_count: 2, feedback: [{ question: "Q1", student_answer: "A", correct_answer: "B", is_correct: false, explanation: "Reason", evidence: "Source quote" }] },
    }, onContinue() {},
  });
  assert.match(html, /75%/);
  assert.match(html, /50%/);
  assert.match(html, /Correct answer:<\/strong> B/);
  assert.match(html, /Source quote/);
});

test("Results returns no markup until feedback exists", async () => {
  const { default: Results } = await loadComponent("Results.jsx");
  assert.equal(markup(Results, { profile: {}, feedback: null, onContinue() {} }), "");
});
