/**
 * Chat input bar with auto-resize textarea and animated send button.
 */
import React, { useState, useRef, useEffect } from 'react';
import { Send, Sparkles } from 'lucide-react';

const SUGGESTIONS = [
  'When am I eligible for health insurance?',
  'How do I set up my company email?',
  'What is the vacation policy?',
  'Show me my pending tasks',
  'Add "Complete benefits enrollment" to my tasks',
];

const ChatInput = ({ onSend, disabled }) => {
  const [message, setMessage] = useState('');
  const [showSuggestions, setShowSuggestions] = useState(false);
  const textareaRef = useRef(null);

  // Auto-resize textarea
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 140) + 'px';
  }, [message]);

  const handleSubmit = (e) => {
    e?.preventDefault();
    if (message.trim() && !disabled) {
      onSend(message.trim());
      setMessage('');
      setShowSuggestions(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
    if (e.key === 'Escape') setShowSuggestions(false);
  };

  const useSuggestion = (s) => {
    setMessage(s);
    setShowSuggestions(false);
    textareaRef.current?.focus();
  };

  const canSend = message.trim().length > 0 && !disabled;

  return (
    <div className="chat-input-wrapper">
      {/* Suggestion pills */}
      {showSuggestions && !message && (
        <div className="suggestions-bar animate-fade-in">
          {SUGGESTIONS.map((s, i) => (
            <button key={i} className="suggestion-pill" onClick={() => useSuggestion(s)}>
              {s}
            </button>
          ))}
        </div>
      )}

      <form className="chat-input-form" onSubmit={handleSubmit}>
        {/* Sparkle / suggestion toggle */}
        <button
          type="button"
          className={`input-btn input-btn--sparks ${showSuggestions ? 'active' : ''}`}
          onClick={() => setShowSuggestions(s => !s)}
          title="Show suggestions"
          tabIndex={-1}
        >
          <Sparkles size={18} />
        </button>

        <textarea
          ref={textareaRef}
          id="chat-input"
          value={message}
          onChange={(e) => setMessage(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask about policies, benefits, IT setup, or manage tasks…"
          disabled={disabled}
          className="chat-textarea"
          rows={1}
        />

        <button
          type="submit"
          disabled={!canSend}
          className={`input-btn input-btn--send ${canSend ? 'active' : ''}`}
          title="Send message"
        >
          <Send size={16} />
        </button>
      </form>

      <p className="input-hint">Enter to send · Shift+Enter for new line</p>
    </div>
  );
};

export default ChatInput;
