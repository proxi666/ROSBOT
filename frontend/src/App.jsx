import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Bot,
  Brain,
  ChevronDown,
  History,
  Loader2,
  Menu,
  MessageSquare,
  Plus,
  Send,
  Trash2,
  User,
  X,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { oneLight } from 'react-syntax-highlighter/dist/esm/styles/prism';
import HolographicContainer from './components/ui/HolographicContainer';
import { cn } from './lib/utils';

const API_URL = import.meta.env.VITE_API_URL || '';
const HISTORY_KEY = 'rosbot_history';
const THREAD_KEY = 'rosbot_current_thread';

function MarkdownContent({ content }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        code({ inline, className, children, ...props }) {
          const match = /language-(\w+)/.exec(className || '');
          if (!inline && match) {
            return (
              <div className="my-4 overflow-hidden rounded-md border border-slate-200 bg-white">
                <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50 px-3 py-2">
                  <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">{match[1]}</span>
                </div>
                <SyntaxHighlighter
                  style={oneLight}
                  language={match[1]}
                  PreTag="div"
                  customStyle={{ margin: 0, padding: '1rem', background: '#ffffff' }}
                  {...props}
                >
                  {String(children).replace(/\n$/, '')}
                </SyntaxHighlighter>
              </div>
            );
          }

          return (
            <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-sm text-slate-800" {...props}>
              {children}
            </code>
          );
        },
        h1: ({ children }) => <h1 className="mt-4 mb-2 text-xl font-semibold text-slate-950">{children}</h1>,
        h2: ({ children }) => <h2 className="mt-4 mb-2 text-lg font-semibold text-slate-900">{children}</h2>,
        h3: ({ children }) => <h3 className="mt-3 mb-2 text-base font-semibold text-slate-900">{children}</h3>,
        p: ({ children }) => <p className="my-2 leading-7 text-slate-700">{children}</p>,
        ul: ({ children }) => <ul className="my-3 list-disc space-y-1 pl-5 text-slate-700">{children}</ul>,
        ol: ({ children }) => <ol className="my-3 list-decimal space-y-1 pl-5 text-slate-700">{children}</ol>,
        li: ({ children }) => <li className="pl-1 leading-7">{children}</li>,
        a: ({ href, children }) => (
          <a href={href} target="_blank" rel="noreferrer" className="font-medium text-teal-700 underline underline-offset-2">
            {children}
          </a>
        ),
        blockquote: ({ children }) => (
          <blockquote className="my-4 border-l-4 border-amber-400 bg-amber-50 px-4 py-2 text-slate-700">
            {children}
          </blockquote>
        ),
      }}
    >
      {content}
    </ReactMarkdown>
  );
}

function RenderMessage({ content }) {
  const parts = content.split(/<think>([\s\S]*?)<\/think>/g);

  return (
    <div className="space-y-2">
      {parts.map((part, index) => {
        if (!part.trim()) return null;

        if (index % 2 === 1) {
          return (
            <details key={index} className="group my-3 overflow-hidden rounded-md border border-slate-200 bg-slate-50">
              <summary className="flex cursor-pointer items-center gap-2 px-3 py-2 text-sm font-medium text-slate-600">
                <Brain className="h-4 w-4 text-teal-700" />
                Reasoning note
                <ChevronDown className="ml-auto h-4 w-4 transition-transform group-open:rotate-180" />
              </summary>
              <div className="border-t border-slate-200 bg-white px-4 py-3">
                <MarkdownContent content={part} />
              </div>
            </details>
          );
        }

        return <MarkdownContent key={index} content={part} />;
      })}
    </div>
  );
}

function ThreadItem({ item, active, onOpen, onDelete }) {
  return (
    <div
      className={cn(
        'group grid w-full grid-cols-[1fr_auto] items-start gap-2 rounded-md border transition',
        active
          ? 'border-teal-300 bg-teal-50 text-teal-950'
          : 'border-transparent bg-white text-slate-700 hover:border-slate-200 hover:bg-slate-50'
      )}
    >
      <button type="button" onClick={onOpen} className="grid min-w-0 grid-cols-[auto_1fr] items-start gap-3 px-3 py-3 text-left">
        <MessageSquare className={cn('mt-0.5 h-4 w-4', active ? 'text-teal-700' : 'text-slate-400')} />
        <span className="min-w-0">
          <span className="block truncate text-sm font-medium">{item.title}</span>
          <span className="mt-1 block text-xs text-slate-400">{item.time}</span>
        </span>
      </button>
      <button
        type="button"
        onClick={onDelete}
        className="mr-2 mt-2 rounded p-1 text-slate-300 opacity-0 transition hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100"
        aria-label="Delete thread"
      >
        <Trash2 className="h-4 w-4" />
      </button>
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [status, setStatus] = useState('Ready');
  const [threadId, setThreadId] = useState(() => localStorage.getItem(THREAD_KEY));
  const [showSidebar, setShowSidebar] = useState(true);
  const [chatHistory, setChatHistory] = useState(() => {
    const saved = localStorage.getItem(HISTORY_KEY);
    return saved ? JSON.parse(saved) : [];
  });

  const messagesEndRef = useRef(null);
  const scrollContainerRef = useRef(null);
  const [shouldAutoScroll, setShouldAutoScroll] = useState(true);

  const hasMessages = messages.length > 0;
  const currentTitle = useMemo(() => {
    if (!threadId) return 'New session';
    return chatHistory.find((item) => item.id === threadId)?.title || 'Active session';
  }, [chatHistory, threadId]);

  useEffect(() => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(chatHistory));
  }, [chatHistory]);

  useEffect(() => {
    if (threadId) {
      localStorage.setItem(THREAD_KEY, threadId);
    } else {
      localStorage.removeItem(THREAD_KEY);
    }
  }, [threadId]);

  useEffect(() => {
    if (shouldAutoScroll) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, shouldAutoScroll]);

  const loadThread = async (id) => {
    if (!id || id === threadId && messages.length > 0) return;
    setIsLoading(true);
    setStatus('Loading');

    try {
      const res = await fetch(`${API_URL}/chat/${id}`);
      const data = await res.json();
      setMessages(data.messages || []);
      setThreadId(id);
      setShouldAutoScroll(true);
      setStatus('Ready');
    } catch (error) {
      console.error('Failed to load thread', error);
      setStatus('Error');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    const initialThreadId = localStorage.getItem(THREAD_KEY);
    if (!initialThreadId) return;

    let cancelled = false;

    async function loadInitialThread() {
      setIsLoading(true);
      setStatus('Loading');

      try {
        const res = await fetch(`${API_URL}/chat/${initialThreadId}`);
        const data = await res.json();
        if (!cancelled) {
          setMessages(data.messages || []);
          setThreadId(initialThreadId);
          setShouldAutoScroll(true);
          setStatus('Ready');
        }
      } catch (error) {
        console.error('Failed to load thread', error);
        if (!cancelled) setStatus('Error');
      } finally {
        if (!cancelled) setIsLoading(false);
      }
    }

    loadInitialThread();
    return () => {
      cancelled = true;
    };
  }, []);

  const startNewChat = () => {
    setThreadId(null);
    setMessages([]);
    setStatus('Ready');
    setInput('');
  };

  const deleteThread = (event, id) => {
    event.stopPropagation();
    setChatHistory((prev) => prev.filter((item) => item.id !== id));
    if (threadId === id) startNewChat();
  };

  const handleScroll = () => {
    if (!scrollContainerRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = scrollContainerRef.current;
    setShouldAutoScroll(scrollHeight - scrollTop - clientHeight < 120);
  };

  const handleSubmit = async () => {
    const message = input.trim();
    if (!message || isLoading) return;

    const userMsg = { role: 'user', content: message };
    setMessages((prev) => [...prev, userMsg, { role: 'assistant', content: '' }]);
    setInput('');
    setIsLoading(true);
    setStatus('Processing');
    setShouldAutoScroll(true);

    try {
      const response = await fetch(`${API_URL}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, thread_id: threadId }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`Request failed with status ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let currentThreadId = threadId;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';

        for (const eventText of events) {
          const line = eventText.split('\n').find((entry) => entry.startsWith('data: '));
          if (!line) continue;

          const data = JSON.parse(line.slice(6));
          if (data.type === 'token') {
            setMessages((prev) => {
              const next = [...prev];
              next[next.length - 1] = {
                ...next[next.length - 1],
                content: next[next.length - 1].content + data.content,
              };
              return next;
            });
          } else if (data.type === 'status') {
            setStatus(data.content.replace(/^Processing:\s*/i, '').replace(/\.\.\.$/, ''));
          } else if (data.type === 'error') {
            throw new Error(data.content);
          } else if (data.type === 'end') {
            setStatus('Ready');
            if (data.thread_id && data.thread_id !== currentThreadId) {
              currentThreadId = data.thread_id;
              setThreadId(data.thread_id);
              setChatHistory((prev) => {
                if (prev.find((item) => item.id === data.thread_id)) return prev;
                return [
                  {
                    id: data.thread_id,
                    title: message.slice(0, 52),
                    time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
                  },
                  ...prev,
                ];
              });
            }
          }
        }
      }
    } catch (error) {
      console.error('Stream error', error);
      setStatus('Error');
      setMessages((prev) => {
        const next = [...prev];
        next[next.length - 1] = {
          ...next[next.length - 1],
          content: `${next[next.length - 1].content}\n\nConnection error: ${error.message}`,
        };
        return next;
      });
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      handleSubmit();
    }
  };

  const isThinking = isLoading && messages[messages.length - 1]?.role === 'assistant' && !messages[messages.length - 1]?.content;

  return (
    <div className="flex h-screen min-h-screen bg-[#f5f7fb] text-slate-900">
      <aside
        className={cn(
          'fixed inset-y-0 left-0 z-40 w-[320px] border-r border-slate-200 bg-white transition-transform lg:static lg:translate-x-0',
          showSidebar ? 'translate-x-0' : '-translate-x-full'
        )}
      >
        <div className="flex h-full flex-col">
          <div className="border-b border-slate-200 px-5 py-5">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <img src="/rosbot-mark.svg" alt="" className="h-10 w-10" />
                <div>
                  <h1 className="text-lg font-semibold tracking-tight text-slate-950">ROSBOT</h1>
                  <p className="text-sm text-slate-500">Built by Siddhant Diwaker</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setShowSidebar(false)}
                className="rounded-md p-2 text-slate-400 hover:bg-slate-100 hover:text-slate-700 lg:hidden"
                aria-label="Close history"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <button
              type="button"
              onClick={startNewChat}
              className="mt-5 flex w-full items-center justify-center gap-2 rounded-md bg-slate-950 px-4 py-3 text-sm font-semibold text-white transition hover:bg-slate-800"
            >
              <Plus className="h-4 w-4" />
              New chat
            </button>
          </div>

          <div className="flex items-center gap-2 px-5 pt-5 text-xs font-semibold uppercase tracking-wide text-slate-400">
            <History className="h-4 w-4" />
            History
          </div>

          <div className="flex-1 overflow-y-auto px-3 py-3">
            {chatHistory.length === 0 ? (
              <div className="rounded-md border border-dashed border-slate-200 px-4 py-6 text-sm text-slate-400">
                No saved sessions
              </div>
            ) : (
              <div className="space-y-1">
                {chatHistory.map((item) => (
                  <ThreadItem
                    key={item.id}
                    item={item}
                    active={threadId === item.id}
                    onOpen={() => loadThread(item.id)}
                    onDelete={(event) => deleteThread(event, item.id)}
                  />
                ))}
              </div>
            )}
          </div>
        </div>
      </aside>

      {showSidebar && (
        <button
          type="button"
          aria-label="Close sidebar overlay"
          className="fixed inset-0 z-30 bg-slate-950/20 lg:hidden"
          onClick={() => setShowSidebar(false)}
        />
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-16 flex-shrink-0 items-center justify-between border-b border-slate-200 bg-white px-4 md:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setShowSidebar(true)}
              className="rounded-md p-2 text-slate-500 hover:bg-slate-100 hover:text-slate-800 lg:hidden"
              aria-label="Open history"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <p className="truncate text-sm font-medium text-slate-950">{currentTitle}</p>
              <p className="text-xs text-slate-500">Status: {status}</p>
            </div>
          </div>
          <div className="flex items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
            <span className={cn('h-2 w-2 rounded-full', status === 'Error' ? 'bg-rose-500' : 'bg-emerald-500')} />
            Local
          </div>
        </header>

        <section className="min-h-0 flex-1 p-3 md:p-6">
          <HolographicContainer className="mx-auto h-full max-w-6xl">
            <div
              ref={scrollContainerRef}
              onScroll={handleScroll}
              className="flex-1 overflow-y-auto px-4 py-5 md:px-8 md:py-8"
            >
              {!hasMessages && (
                <div className="mx-auto flex h-full max-w-3xl items-center justify-center">
                  <div className="text-center">
                    <img src="/rosbot-mark.svg" alt="" className="mx-auto h-16 w-16" />
                    <h2 className="mt-5 text-2xl font-semibold tracking-tight text-slate-950">ROSBOT</h2>
                    <p className="mt-2 text-sm text-slate-500">ROS 2 retrieval assistant</p>
                  </div>
                </div>
              )}

              <div className="mx-auto max-w-4xl space-y-6">
                {messages.map((msg, index) => {
                  const isUser = msg.role === 'user';
                  return (
                    <div key={`${msg.role}-${index}`} className={cn('flex gap-3', isUser && 'justify-end')}>
                      {!isUser && (
                        <div className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full bg-teal-100 text-teal-700">
                          <Bot className="h-5 w-5" />
                        </div>
                      )}

                      <div
                        className={cn(
                          'max-w-[min(780px,85%)] rounded-lg border px-4 py-3 shadow-sm',
                          isUser
                            ? 'border-slate-900 bg-slate-950 text-white'
                            : 'border-slate-200 bg-white text-slate-800'
                        )}
                      >
                        {isThinking && index === messages.length - 1 ? (
                          <div className="flex items-center gap-2 text-sm font-medium text-slate-500">
                            <Loader2 className="h-4 w-4 animate-spin text-teal-700" />
                            Processing
                          </div>
                        ) : isUser ? (
                          <p className="whitespace-pre-wrap leading-7">{msg.content}</p>
                        ) : (
                          <RenderMessage content={msg.content} />
                        )}
                      </div>

                      {isUser && (
                        <div className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full bg-amber-100 text-amber-700">
                          <User className="h-5 w-5" />
                        </div>
                      )}
                    </div>
                  );
                })}
                <div ref={messagesEndRef} />
              </div>
            </div>

            <div className="border-t border-slate-200 bg-white px-4 py-4 md:px-6">
              <div className="mx-auto flex max-w-4xl items-end gap-3">
                <textarea
                  value={input}
                  onChange={(event) => setInput(event.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder="Ask a ROS 2 question"
                  disabled={isLoading}
                  rows={1}
                  className="min-h-11 flex-1 resize-none rounded-md border border-slate-300 bg-white px-4 py-3 text-sm leading-5 text-slate-900 outline-none transition placeholder:text-slate-400 focus:border-teal-500 focus:ring-4 focus:ring-teal-100 disabled:cursor-not-allowed disabled:bg-slate-50"
                />
                <button
                  type="button"
                  onClick={handleSubmit}
                  disabled={isLoading || !input.trim()}
                  className="flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-md bg-teal-700 text-white transition hover:bg-teal-800 disabled:cursor-not-allowed disabled:bg-slate-300"
                  aria-label="Send message"
                >
                  {isLoading ? <Loader2 className="h-5 w-5 animate-spin" /> : <Send className="h-5 w-5" />}
                </button>
              </div>
            </div>
          </HolographicContainer>
        </section>
      </main>
    </div>
  );
}
