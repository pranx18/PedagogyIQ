import { useEffect, useState } from "react";
import ProjectGenerationFailure from "./ProjectGenerationFailure.js";

function renderInline(text) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) return <strong key={index}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("`") && part.endsWith("`")) return <code key={index}>{part.slice(1, -1)}</code>;
    return part;
  });
}

function removeRepeatedStepNumber(text, expectedNumber) {
  const normalized = text.trimStart();
  const prefix = normalized.match(/^(?:\*\*)?(?:step\s+)?(\d+)[.):](?:\*\*)?\s+/i);
  if (prefix && Number(prefix[1]) === expectedNumber) {
    return normalized.slice(prefix[0].length);
  }
  return text;
}

export function MarkdownLesson({ content, title }) {
  const lines = (content || "").trim().split("\n");
  if (lines[0]?.trim().toLowerCase().match(/^```(?:markdown|md)?$/)) lines.shift();
  if (lines.at(-1)?.trim() === "```") lines.pop();
  const blocks = [];
  let paragraph = [];
  let list = [];
  let listType = null;
  let code = null;
  let codeLanguage = "";
  const flushParagraph = () => { if (paragraph.length) blocks.push({ type: "p", text: paragraph.join(" ") }); paragraph = []; };
  const flushList = () => { if (list.length) blocks.push({ type: listType, items: list }); list = []; listType = null; };
  lines.forEach(line => {
    const trimmed = line.trim();
    const fence = trimmed.match(/^```([\w+-]*)\s*$/);
    if (code && fence) {
      blocks.push({ type: "code", text: code.join("\n"), language: codeLanguage });
      code = null;
      codeLanguage = "";
      return;
    } else if (code) {
      code.push(line);
      return;
    }
    if (fence) { flushParagraph(); flushList(); code = []; codeLanguage = fence[1]; return; }
    if (!trimmed || /^[-*_]{1,3}$/.test(trimmed)) { flushParagraph(); flushList(); return; }
    const heading = trimmed.match(/^(#{1,3})\s+(.+)$/);
    const item = trimmed.match(/^([-*]|\d+\.)\s+(.+)$/);
    if (trimmed.startsWith("> ")) { flushParagraph(); flushList(); blocks.push({ type: "blockquote", text: trimmed.slice(2) }); }
    else if (heading) {
      flushParagraph(); flushList();
      const normalizedTitle = (title || "").trim().toLowerCase().replace(/^understanding\s+/, "");
      const normalizedHeading = heading[2].trim().toLowerCase().replace(/^understanding\s+/, "");
      if (normalizedHeading !== normalizedTitle) blocks.push({ type: `h${heading[1].length}`, text: heading[2] });
    }
    else if (item) {
      flushParagraph();
      const type = /^\d/.test(item[1]) ? "ol" : "ul";
      if (listType && listType !== type) flushList();
      listType = type;
      const content = type === "ol" ? removeRepeatedStepNumber(item[2], list.length + 1) : item[2];
      list.push(content);
    }
    else { flushList(); paragraph.push(trimmed); }
  });
  if (code) blocks.push({ type: "code", text: code.join("\n"), language: codeLanguage });
  flushParagraph(); flushList();
  return <div className="lesson-markdown">{blocks.map((block, index) => {
    if (block.type === "ul" || block.type === "ol") { const Tag = block.type; return <Tag key={index}>{block.items.map((item, itemIndex) => <li key={itemIndex}>{renderInline(item)}</li>)}</Tag>; }
    if (block.type === "blockquote") return <blockquote key={index}>{renderInline(block.text)}</blockquote>;
    if (block.type === "code") return <pre key={index} className="lesson-code"><code>{block.text}</code></pre>;
    const Tag = block.type;
    return <Tag key={index}>{renderInline(block.text)}</Tag>;
  })}</div>;
}

export default function Lesson({ setupOnly, onGenerate, topic, style, lesson, quiz, onContinue, onChat, sourceText, onSourceTextChange, quizLoading = false, generationError = "", generationLoading = false }) {
  const interactiveLesson = Boolean(lesson?.interactive || ["Lecture", "Project Method"].includes(lesson?.style));
  const stepwiseLesson = Boolean(lesson?.tutor_flow);
  const [messages, setMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [chatError, setChatError] = useState("");
  const [streamedReply, setStreamedReply] = useState("");

  useEffect(() => {
    if (interactiveLesson) setMessages(lesson.chat_messages?.length ? lesson.chat_messages : [{ role: "assistant", content: lesson.lesson }]);
    else setMessages([]);
    setChatInput("");
    setChatError("");
    setStreamedReply("");
  }, [lesson?.lesson_id, interactiveLesson, lesson?.lesson, lesson?.chat_messages]);

  const sendChatMessage = async (event) => {
    event.preventDefault();
    const message = chatInput.trim();
    if (!message || chatBusy) return;
    const previousMessages = messages;
    setMessages([...previousMessages, { role: "user", content: message }]);
    setChatInput("");
    setChatBusy(true);
    setChatError("");
    setStreamedReply("");
    try {
      const response = await onChat({ message, conversation: previousMessages, onStreamEvent: event => {
        setStreamedReply(previous => {
          if (event.type === "trim") return event.text || "";
          if (event.type === "token" || event.type === "append") return previous + (event.text || "");
          if (event.type === "replace" && !stepwiseLesson) return event.text || "";
          return previous;
        });
      } });
      setMessages(response.messages || [...previousMessages, { role: "user", content: message }, { role: "assistant", content: response.reply }]);
    } catch (error) {
      setChatError(error.message || "The tutor could not reply. Please try again.");
    } finally {
      setChatBusy(false);
      setStreamedReply("");
    }
  };

  if (setupOnly) return (
    <section className="card">
      <h2>Build your personalized lesson</h2>
      <p className="muted">{style === "Project Method" ? "Add your course notes or syllabus to create Python coding challenges for your study material." : "Add notes, a textbook excerpt, or syllabus material for your lesson."}</p>
      <div className="grid grid-2" style={{ marginTop: 20 }}>
        <div className="dim-card"><div className="muted small">Concept</div><div className="stat compact">{topic}</div></div>
        <div className="dim-card"><div className="muted small">Selected teaching style</div><div className="stat compact accent">{style}</div></div>
      </div>
      <label className="input-label">Study material</label>
      <textarea value={sourceText} onChange={e => onSourceTextChange(e.target.value)} />
      {generationError && <ProjectGenerationFailure onRetry={() => onGenerate(sourceText)} busy={generationLoading} />}
      <div className="actions"><button className="btn" onClick={() => onGenerate(sourceText)}>{style === "Project Method" ? "Create Coding Projects →" : "Generate Lesson →"}</button></div>
    </section>
  );

  return (
    <section className="card">
      <h2>{lesson.concept || lesson.topic}</h2>
      {interactiveLesson ? (
        <div className="tutor-chat" aria-label={`${lesson.style} tutor chat`}>
          <div className="tutor-chat-messages" aria-live="polite">
            {messages.map((message, index) => <div className={`tutor-message ${message.role}`} key={`${index}-${message.role}`}><span className="tutor-message-label">{message.role === "assistant" ? "Tutor" : "You"}</span><div className="lesson"><MarkdownLesson content={message.content} title={lesson.concept || lesson.topic} /></div></div>)}
            {chatBusy && <div className="tutor-message assistant"><span className="tutor-message-label">Tutor</span>{streamedReply ? <div className="lesson"><MarkdownLesson content={streamedReply} title={lesson.concept || lesson.topic} /></div> : <div className="muted">Thinking through your response…</div>}</div>}
          </div>
          {chatError && <p className="error-text" role="alert">{chatError}</p>}
          {lesson.chat_status !== "completed" && <form className="tutor-chat-form" onSubmit={sendChatMessage}>
            <textarea aria-label="Your response to the tutor" value={chatInput} onChange={event => setChatInput(event.target.value)} onKeyDown={event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendChatMessage(event); } }} placeholder="Write your response… (Enter to send, Shift+Enter for a new line)" rows={2} />
            <button className="btn" type="submit" disabled={chatBusy || !chatInput.trim()}>{chatBusy ? "Sending…" : "Send"}</button>
          </form>}
        </div>
      ) : <div className="lesson" style={{ marginTop: 20 }}><MarkdownLesson content={lesson.lesson} title={lesson.concept || lesson.topic} /></div>}
      {(!stepwiseLesson || lesson.tutor_finished) && <div className="actions"><button className="btn" onClick={onContinue} disabled={quizLoading || chatBusy}>{quizLoading ? "Preparing your quiz..." : stepwiseLesson ? "Continue to quiz" : interactiveLesson && lesson.chat_status !== "completed" ? "Finish lesson & view summary" : lesson.style === "Lecture" ? "Continue to Project Method" : quiz ? "Take Adaptive Quiz" : "Generate Adaptive Quiz"}</button></div>}
    </section>
  );
}
