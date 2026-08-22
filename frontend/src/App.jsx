import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import ChatMessage from './components/ChatMessage'; // We'll rewrite this too, or inline it
import TaskList from './components/TaskList';
import { chatApi, adminApi } from './services/api';

const WELCOME = {
  role: 'assistant',
  content:
    "Welcome aboard, **Alex**! I'm your Onboarding Assistant — here to help you settle in smoothly.\n\n" +
    "I can help you with:\n\n" +
    "• **Benefits** — Health insurance, 401(k), PTO, and more\n" +
    "• **IT Setup** — Equipment, accounts, VPN, software\n" +
    "• **Company Policies** — Code of conduct, work hours, handbook\n" +
    "• **Task Management** — Create, track, and update your onboarding tasks\n\n" +
    "What would you like to know first?",
  sources: [],
  timestamp: new Date().toISOString(),
  chips: [
    { text: 'Tell me about benefits', icon: 'fa-heart-pulse' },
    { text: 'IT setup guide', icon: 'fa-laptop' },
    { text: 'Show my tasks', icon: 'fa-list-check' }
  ]
};

function App() {
  const [messages, setMessages] = useState([WELCOME]);
  const [conversationId, setConversationId] = useState(null);
  const [loading, setLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(window.innerWidth > 860);
  const [input, setInput] = useState('');
  
  const messagesEndRef = useRef(null);
  const taskListRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  useEffect(() => {
    const handleResize = () => {
      if (window.innerWidth <= 860) setSidebarOpen(false);
      else setSidebarOpen(true);
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  const handleSend = async (text = input) => {
    if (!text.trim()) return;
    
    const userMsg = { role: 'user', content: text, timestamp: new Date().toISOString() };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    if (inputRef.current) {
      inputRef.current.style.height = 'auto';
    }
    setLoading(true);

    try {
      const res = await chatApi.sendMessage(text, conversationId);
      if (res.conversation_id) setConversationId(res.conversation_id);

      const aiMsg = {
        role: 'assistant',
        content: res.response,
        sources: res.sources || [],
        timestamp: new Date().toISOString(),
      };
      setMessages(prev => [...prev, aiMsg]);

      if (res.tasks_updated) {
        taskListRef.current?.refresh();
      }
    } catch (err) {
      const errMsg = {
        role: 'assistant',
        content: '⚠️ I encountered an error processing your request. Please try again.',
        sources: [],
        timestamp: new Date().toISOString(),
      };
      setMessages(prev => [...prev, errMsg]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleInput = (e) => {
    setInput(e.target.value);
    e.target.style.height = 'auto';
    e.target.style.height = Math.min(e.target.scrollHeight, 120) + 'px';
  };

  const resetChat = () => {
    setMessages([WELCOME]);
    setConversationId(null);
  };

  return (
    <>
      <div className="bg-atmosphere">
        <div className="orb"></div>
        <div className="orb"></div>
        <div className="orb"></div>
      </div>
      <div className="bg-grid"></div>

      <div className="app">
        <TaskList ref={taskListRef} isOpen={sidebarOpen} />

        <main className="chat-main">
          <header className="chat-header">
            <button className="toggle-btn" onClick={() => setSidebarOpen(!sidebarOpen)}>
              <i className="fas fa-bars"></i>
            </button>
            <div className="chat-header-info">
              <div className="title">
                <span className="online-dot"></span>
                Onboarding Assistant
              </div>
              <div className="subtitle">Ask me about benefits, IT setup, policies, or task management</div>
            </div>
            <div className="chat-header-actions">
              <button onClick={resetChat} title="New conversation">
                <i className="fas fa-plus"></i>
              </button>
              <button onClick={() => setSidebarOpen(!sidebarOpen)} title="Tasks panel">
                <i className="fas fa-list-check"></i>
              </button>
            </div>
          </header>

          <div className="chat-messages">
            {messages.map((msg, i) => (
              <div key={i} className={`message ${msg.role === 'user' ? 'user' : 'ai'}`}>
                <div className="msg-avatar">
                  {msg.role === 'ai' ? 'O' : <i className="fas fa-user"></i>}
                </div>
                <div className="msg-content">
                  <div className="prose">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  </div>
                  
                  {msg.sources && msg.sources.length > 0 && (
                    <div className="msg-sources mt-2">
                      <details>
                        <summary className="sources-toggle cursor-pointer text-xs text-orange-400">
                          <i className="fas fa-book-open"></i> {msg.sources.length} sources
                        </summary>
                        <div className="sources-list mt-2 flex flex-col gap-2">
                          {msg.sources.map((s, idx) => (
                            <div key={idx} className="source-card p-2 bg-slate-800/50 rounded-lg text-xs">
                              <div className="source-name font-bold text-orange-400">{s.file_name}</div>
                            </div>
                          ))}
                        </div>
                      </details>
                    </div>
                  )}

                  {msg.chips && msg.chips.length > 0 && (
                    <div className="quick-chips">
                      {msg.chips.map((c, idx) => (
                        <button key={idx} className="chip" onClick={() => handleSend(c.text)}>
                          {c.icon && <i className={`fas ${c.icon}`}></i>} {c.text}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}

            {loading && (
              <div className="typing-indicator show">
                <div className="msg-avatar" style={{background: 'linear-gradient(135deg, var(--accent), #ea580c)', color: '#0e0f13', fontWeight: 700, fontFamily: "'Space Grotesk', sans-serif"}}>O</div>
                <div className="typing-dots">
                  <span></span><span></span><span></span>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          <div className="chat-input-area">
            <div className="input-wrapper">
              <textarea 
                ref={inputRef}
                rows="1" 
                placeholder="Ask about benefits, IT setup, policies, or your tasks..." 
                value={input}
                onChange={handleInput}
                onKeyDown={handleKeyDown}
                disabled={loading}
              />
              <button 
                className="send-btn" 
                onClick={() => handleSend()} 
                disabled={!input.trim() || loading}
              >
                <i className="fas fa-arrow-up"></i>
              </button>
            </div>
            <div className="input-hint">Try: "What are my benefits?" or "Create a task: Complete safety training"</div>
          </div>
        </main>
      </div>
    </>
  );
}

export default App;
