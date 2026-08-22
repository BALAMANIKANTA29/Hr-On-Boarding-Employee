/**
 * Individual chat message component with premium design.
 */
import React, { useState } from 'react';
import { Bot, User, ChevronDown, ChevronUp, FileText } from 'lucide-react';
import ReactMarkdown from 'react-markdown';

const ChatMessage = ({ message }) => {
  const isUser = message.role === 'user';
  const [sourcesExpanded, setSourcesExpanded] = useState(false);

  return (
    <div
      className={`flex-msg animate-fade-in ${isUser ? 'flex-msg--user' : 'flex-msg--ai'}`}
    >
      {/* Avatar */}
      <div className={`msg-avatar ${isUser ? 'msg-avatar--user' : 'msg-avatar--ai'}`}>
        {isUser ? <User size={16} color="#fff" /> : <Bot size={16} color="#fff" />}
      </div>

      {/* Content column */}
      <div className={`msg-col ${isUser ? 'msg-col--user' : ''}`}>
        {/* Bubble */}
        <div className={`msg-bubble ${isUser ? 'msg-bubble--user' : 'msg-bubble--ai'}`}>
          {isUser ? (
            <p style={{ margin: 0 }}>{message.content}</p>
          ) : (
            <div className="prose">
              <ReactMarkdown>{message.content}</ReactMarkdown>
            </div>
          )}
        </div>

        {/* Sources */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <div className="msg-sources">
            <button
              className="sources-toggle"
              onClick={() => setSourcesExpanded(s => !s)}
            >
              <FileText size={11} />
              {message.sources.length} source{message.sources.length > 1 ? 's' : ''}
              {sourcesExpanded ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
            </button>

            {sourcesExpanded && (
              <div className="sources-list animate-fade-in">
                {message.sources.map((src, idx) => (
                  <div key={idx} className="source-card">
                    <p className="source-name">📄 {src.name.replace(/_/g, ' ')}</p>
                    <p className="source-excerpt">{src.excerpt}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Timestamp */}
        <span className="msg-time">
          {new Date(message.timestamp).toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
          })}
        </span>
      </div>
    </div>
  );
};

export default ChatMessage;
