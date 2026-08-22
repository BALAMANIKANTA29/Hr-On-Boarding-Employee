import React, { useState, useEffect, useCallback, useImperativeHandle, forwardRef } from 'react';
import { taskApi } from '../services/api';
import confetti from 'canvas-confetti';

const TaskList = forwardRef(({ isOpen }, ref) => {
  const [tasks, setTasks] = useState([]);
  const [counts, setCounts] = useState({});

  const fetchTasks = useCallback(async () => {
    try {
      const data = await taskApi.listTasks({});
      setTasks(data?.tasks || []);
      setCounts(data?.counts || {});
    } catch (err) {
      console.error('Failed to fetch tasks:', err);
    }
  }, []);

  useEffect(() => { fetchTasks(); }, [fetchTasks]);
  useImperativeHandle(ref, () => ({ refresh: fetchTasks }), [fetchTasks]);

  const toggleTaskComplete = async (task) => {
    try {
      const nextStatus = task.status === 'COMPLETED' ? 'PENDING' : 'COMPLETED';
      await taskApi.updateTaskStatus(task.id, nextStatus);
      if (nextStatus === 'COMPLETED') {
        confetti({ particleCount: 100, spread: 70, origin: { y: 0.6 } });
      }
      fetchTasks();
    } catch (err) { console.error(err); }
  };

  const clearAllTasks = async () => {
    // In a real app we might call a bulk delete API, here we just loop for now
    const completed = tasks.filter(t => t.status === 'COMPLETED');
    for (const t of completed) {
      await taskApi.deleteTask(t.id);
    }
    fetchTasks();
  };

  const exportTasks = () => {
    if (tasks.length === 0) return;
    const blob = new Blob([JSON.stringify(tasks, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'onboarding-tasks.json'; a.click();
    URL.revokeObjectURL(url);
  };

  const formatDate = (dateStr) => {
    if (!dateStr) return '';
    const d = new Date(dateStr);
    const months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
    return `${months[d.getMonth()]} ${d.getDate()}`;
  };

  const getTagClass = (category) => {
    const cat = category?.toUpperCase() || 'GENERAL';
    if (cat.includes('IT') || cat.includes('TECH')) return 'tag-it';
    if (cat.includes('HR')) return 'tag-hr';
    if (cat.includes('DOC')) return 'tag-docs';
    if (cat.includes('FINANCE') || cat.includes('PAY')) return 'tag-finance';
    return 'tag-general';
  };

  const pending = tasks.filter(t => t.status !== 'COMPLETED');
  const completed = tasks.filter(t => t.status === 'COMPLETED');
  const total = tasks.length;
  const done = completed.length;
  const pct = total === 0 ? 0 : Math.round((done / total) * 100);

  return (
    <aside className={`sidebar ${!isOpen ? 'collapsed' : ''}`} id="sidebar">
      <div className="sidebar-header">
        <div className="sidebar-brand">
          <div className="logo-icon">O</div>
          <h1>Onboard AI</h1>
          <span className="badge">Beta</span>
        </div>
        <div className="new-hire-card">
          <div className="new-hire-avatar"><i className="fas fa-user"></i></div>
          <div className="new-hire-info">
            <div className="name">Alex Chen</div>
            <div className="role">Software Engineer — Team Nexus</div>
          </div>
        </div>
      </div>

      <div className="task-summary">
        <div className="task-stat pending">
          <div className="num">{pending.length}</div>
          <div className="label">Pending</div>
        </div>
        <div className="task-stat done">
          <div className="num">{completed.length}</div>
          <div className="label">Done</div>
        </div>
        <div className="task-stat" style={{borderColor: 'var(--border)'}}>
          <div className="num" style={{color: 'var(--fg)'}}>{total}</div>
          <div className="label">Total</div>
        </div>
      </div>

      <div className="progress-section">
        <div className="progress-header">
          <span>Onboarding Progress</span>
          <strong>{pct}%</strong>
        </div>
        <div className="progress-track">
          <div className="progress-fill" style={{width: `${pct}%`}}></div>
        </div>
      </div>

      <div className="sidebar-tasks">
        {tasks.length === 0 && (
          <div className="empty-tasks">
            <i className="fas fa-clipboard-check"></i>
            <p>No tasks yet.<br/>Ask me to create one!</p>
          </div>
        )}

        {pending.length > 0 && (
          <>
            <div className="task-section-title">Pending ({pending.length})</div>
            {pending.map(task => (
              <div key={task.id} className={`task-item priority-${task.priority?.toLowerCase() || 'medium'}`}>
                <div className="task-item-header">
                  <div className="task-checkbox" onClick={() => toggleTaskComplete(task)}>
                    <i className="fas fa-check"></i>
                  </div>
                  <div className="task-title">{task.title}</div>
                </div>
                <div className="task-meta">
                  <span className={`task-tag ${getTagClass(task.category)}`}>
                    {(task.category || 'GENERAL').replace(/_/g, ' ')}
                  </span>
                  <span className="task-tag" style={{
                    background: task.priority === 'HIGH' ? 'var(--danger-soft)' : task.priority === 'LOW' ? 'var(--success-soft)' : 'var(--accent-soft)',
                    color: task.priority === 'HIGH' ? 'var(--danger)' : task.priority === 'LOW' ? 'var(--success)' : 'var(--accent)'
                  }}>
                    {task.priority || 'MEDIUM'}
                  </span>
                  {task.due_date && (
                    <span className="task-due"><i className="far fa-clock"></i> {formatDate(task.due_date)}</span>
                  )}
                </div>
              </div>
            ))}
          </>
        )}

        {completed.length > 0 && (
          <>
            <div className="task-section-title" style={{marginTop: 16}}>Completed ({completed.length})</div>
            {completed.map(task => (
              <div key={task.id} className="task-item completed">
                <div className="task-item-header">
                  <div className="task-checkbox checked" onClick={() => toggleTaskComplete(task)}>
                    <i className="fas fa-check"></i>
                  </div>
                  <div className="task-title">{task.title}</div>
                </div>
                <div className="task-meta">
                  <span className={`task-tag ${getTagClass(task.category)}`}>
                    {(task.category || 'GENERAL').replace(/_/g, ' ')}
                  </span>
                </div>
              </div>
            ))}
          </>
        )}
      </div>

      <div className="sidebar-footer">
        <button onClick={clearAllTasks}><i className="fas fa-broom"></i> Clear Done</button>
        <button onClick={exportTasks}><i className="fas fa-download"></i> Export</button>
      </div>
    </aside>
  );
});

TaskList.displayName = 'TaskList';

export default TaskList;
