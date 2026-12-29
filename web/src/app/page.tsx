"use client";

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import Link from "next/link";
import styles from "./page.module.css";

type Citation = {
  source: string;
  page: number;
};

type Message = {
  id: string;
  role: "user" | "assistant";
  text: string;
  citations: Citation[];
  status?: string;
  refused?: boolean;
};

type FeedbackRating = "up" | "down";

const suggestions = [
  "How do I clean the device?",
  "What should I do before storing it?",
  "Where can I find troubleshooting steps?",
];

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState<Record<string, FeedbackRating>>({});
  const [feedbackError, setFeedbackError] = useState("");
  const conversationEnd = useRef<HTMLDivElement>(null);

  useEffect(() => {
    conversationEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function sendQuestion(value: string) {
    const text = value.trim();
    if (!text || busy) return;

    const assistantId = crypto.randomUUID();
    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        role: "user",
        text,
        citations: [],
      },
      { id: assistantId, role: "assistant", text: "", citations: [] },
    ]);
    setQuestion("");
    setError("");
    setFeedbackError("");
    setBusy(true);

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text }),
      });
      if (!response.ok) {
        const body = await response.json();
        throw new Error(body.detail ?? "The assistant could not answer.");
      }
      if (!response.body) {
        throw new Error("The streaming response was empty.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let eventName = "";
      let receivedDone = false;

      function updateAssistant(update: Partial<Message>) {
        setMessages((current) =>
          current.map((message) =>
            message.id === assistantId ? { ...message, ...update } : message,
          ),
        );
      }

      function processFrame(frame: string) {
        for (const line of frame.split("\n")) {
          if (line.startsWith("event: ")) {
            eventName = line.slice(7);
          } else if (line.startsWith("data: ")) {
            const payload = JSON.parse(line.slice(6));
            if (eventName === "status") {
              updateAssistant({ status: (payload as { message: string }).message });
            } else if (eventName === "delta") {
              const nextText = (payload as { text: string }).text;
              setMessages((current) =>
                current.map((message) =>
                  message.id === assistantId
                    ? { ...message, text: message.text + nextText }
                    : message,
                ),
              );
            } else if (eventName === "citations") {
              updateAssistant({ citations: payload as Citation[] });
            } else if (eventName === "done") {
              updateAssistant({
                refused: (payload as { refused: boolean }).refused,
                status: undefined,
              });
              receivedDone = true;
            } else if (eventName === "error") {
              setMessages((current) =>
                current.filter((message) => message.id !== assistantId),
              );
              setError((payload as { detail: string }).detail);
              receivedDone = true;
            }
          }
        }
      }

      while (true) {
        const { done, value: chunk } = await reader.read();
        if (done) break;
        buffer += decoder.decode(chunk, { stream: true }).replace(/\r\n/g, "\n");
        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          processFrame(buffer.slice(0, boundary));
          buffer = buffer.slice(boundary + 2);
          boundary = buffer.indexOf("\n\n");
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) processFrame(buffer);
      if (!receivedDone) {
        throw new Error("The answer stream ended before it was complete.");
      }
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Something went wrong while contacting the assistant.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function rateAnswer(messageId: string, rating: FeedbackRating) {
    setFeedbackError("");
    try {
      const response = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message_id: messageId, rating }),
      });
      if (!response.ok) {
        const body = await response.json();
        throw new Error(body.detail ?? "Your feedback could not be saved.");
      }
      setFeedback((current) => ({ ...current, [messageId]: rating }));
    } catch (caught) {
      setFeedbackError(
        caught instanceof Error
          ? caught.message
          : "Your feedback could not be saved.",
      );
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendQuestion(question);
  }

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendQuestion(question);
    }
  }

  const manualsBase = (
    process.env.NEXT_PUBLIC_MANUALS_BASE_URL ?? "/manuals"
  ).replace(/\/$/, "");

  return (
    <div className={styles.workspace}>
      <aside className={styles.sidebar}>
        <Link className={styles.brand} href="/" aria-label="CareVoice home">
          <span className={styles.brandMark}>c</span>
          <span>carevoice</span>
        </Link>

        <div className={styles.navSectionLabel}>WORKSPACE</div>
        <button className={styles.navItem} type="button" aria-current="page">
          <span className={styles.navIcon}>✳</span>
          New conversation
          <span className={styles.shortcut}>⌘ K</span>
        </button>
        <div className={styles.navItemMuted}>
          <span className={styles.navIcon}>◷</span>
          History
          <span className={styles.soon}>SOON</span>
        </div>

        <div className={styles.sidebarBottom}>
          <div className={styles.sourceCard}>
            <div className={styles.sourceIcon}>▤</div>
            <div>
              <strong>CareVoice manuals</strong>
              <span>Grounded answers only</span>
            </div>
            <span className={styles.sourceStatus} aria-label="Connected" />
          </div>
          <div className={styles.profile}>
            <div className={styles.avatar}>CV</div>
            <div>
              <strong>CareVoice</strong>
              <span>Support workspace</span>
            </div>
            <span className={styles.more}>···</span>
          </div>
        </div>
      </aside>

      <main className={styles.main}>
        <header className={styles.topbar}>
          <div className={styles.breadcrumb}>
            <span>Workspace</span>
            <span className={styles.breadcrumbDivider}>/</span>
            <strong>New conversation</strong>
          </div>
          <div className={styles.topbarRight}>
            <span className={styles.secureBadge}>
              <span className={styles.secureDot} />
              Private &amp; secure
            </span>
            <button className={styles.helpButton} type="button" aria-label="Help">
              ?
            </button>
          </div>
        </header>

        <section className={styles.conversation} aria-label="Chat conversation">
          {messages.length === 0 ? (
            <div className={styles.welcome}>
              <div className={styles.welcomeIcon}>
                <span>✳</span>
              </div>
              <div className={styles.eyebrow}>YOUR CAREVOICE ASSISTANT</div>
              <h1>How can I help?</h1>
              <p>
                Ask a question about your device. Every answer is grounded in
                the CareVoice manuals, with sources you can verify.
              </p>
              <div className={styles.suggestions}>
                {suggestions.map((suggestion) => (
                  <button
                    className={styles.suggestion}
                    key={suggestion}
                    onClick={() => void sendQuestion(suggestion)}
                    type="button"
                  >
                    {suggestion}
                    <span>↗</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className={styles.messageList}>
              {messages.map((message) => (
                <article
                  className={
                    message.role === "user"
                      ? styles.userMessage
                      : styles.assistantMessage
                  }
                  key={message.id}
                >
                  {message.role === "assistant" && (
                    <div className={styles.assistantAvatar}>✳</div>
                  )}
                  <div className={styles.messageContent}>
                    <div className={styles.messageLabel}>
                      {message.role === "user" ? "You" : "CareVoice"}
                    </div>
                    <div
                      className={
                        message.role === "user"
                          ? styles.userBubble
                          : styles.answerText
                      }
                    >
                      {message.text || (
                        <span className={styles.thinking}>
                          <span />
                          <span />
                          <span />
                          {message.status ?? "Finding a grounded answer"}
                        </span>
                      )}
                      {busy &&
                        message.role === "assistant" &&
                        message.id === messages[messages.length - 1]?.id &&
                        message.text && <span className={styles.cursor} />}
                    </div>
                    {message.citations.length > 0 && (
                      <div className={styles.citationBlock}>
                        <div className={styles.citationHeading}>
                          <span>↳</span> SOURCES
                        </div>
                        <div className={styles.citations}>
                          {message.citations.map((citation, index) => (
                            <a
                              className={styles.citation}
                              href={`${manualsBase}/${encodeURIComponent(citation.source)}#page=${citation.page}`}
                              key={`${citation.source}-${citation.page}-${index}`}
                              rel="noreferrer"
                              target="_blank"
                            >
                              <span className={styles.fileIcon}>▤</span>
                              <span>{citation.source}</span>
                              <span className={styles.pageNumber}>
                                p. {citation.page}
                              </span>
                              <span className={styles.externalIcon}>↗</span>
                            </a>
                          ))}
                        </div>
                      </div>
                    )}
                    {message.role === "assistant" &&
                      message.text &&
                      !busy && (
                        <div className={styles.answerActions}>
                          <span>Was this answer helpful?</span>
                          {(["up", "down"] as const).map((rating) => (
                            <button
                              aria-label={
                                rating === "up"
                                  ? "This answer was helpful"
                                  : "This answer was not helpful"
                              }
                              aria-pressed={feedback[message.id] === rating}
                              className={`${styles.feedbackButton} ${
                                feedback[message.id] === rating
                                  ? styles.feedbackSelected
                                  : ""
                              }`}
                              disabled={Boolean(feedback[message.id])}
                              key={rating}
                              onClick={() =>
                                void rateAnswer(message.id, rating)
                              }
                              title={
                                rating === "up"
                                  ? "Helpful"
                                  : "Not helpful"
                              }
                              type="button"
                            >
                              {rating === "up" ? "👍" : "👎"}
                            </button>
                          ))}
                          {feedback[message.id] && (
                            <span className={styles.feedbackThanks}>
                              Thanks for your feedback
                            </span>
                          )}
                        </div>
                      )}
                  </div>
                </article>
              ))}
              <div ref={conversationEnd} />
            </div>
          )}
        </section>

        <div className={styles.composerArea}>
          {(error || feedbackError) && (
            <div className={styles.errorBanner} role="alert">
              <span>!</span> {error || feedbackError}
              {error && (
                <button onClick={() => setError("")} type="button">
                  Dismiss
                </button>
              )}
            </div>
          )}
          <form className={styles.composer} onSubmit={onSubmit}>
            <textarea
              aria-label="Ask CareVoice a question"
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={onComposerKeyDown}
              placeholder="Ask anything about your device..."
              value={question}
              rows={1}
            />
            <div className={styles.composerFooter}>
              <span className={styles.composerHint}>
                <span>↵</span> Enter to send
                <span className={styles.hintDivider}>·</span>
                Shift + Enter for a new line
              </span>
              <button
                aria-label={busy ? "Sending question" : "Send question"}
                className={styles.sendButton}
                disabled={busy || !question.trim()}
                type="submit"
              >
                {busy ? (
                  <span className={styles.sendSpinner} />
                ) : (
                  <span>↑</span>
                )}
              </button>
            </div>
          </form>
          <p className={styles.disclaimer}>
            CareVoice can make mistakes. Check the cited manual for important
            information.
          </p>
        </div>
      </main>
    </div>
  );
}
