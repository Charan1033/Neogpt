"use client";

import React from "react";
import Link from "next/link";
import styles from "./Sidebar.module.css";

interface Conversation {
  id: number;
  title: string;
  updated_at: string;
}

interface SidebarProps {
  conversations: Conversation[];
  currentConversationId: number | null;
  onSelectConversation: (id: number) => void;
  onNewConversation: () => void;
  onDeleteConversation: (id: number) => void;
  isOpen: boolean;
  onToggle: () => void;
}

export default function Sidebar({
  conversations,
  currentConversationId,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  isOpen,
  onToggle,
}: SidebarProps) {
  return (
    <>
      <button className={styles.toggleButton} onClick={onToggle}>
        {isOpen ? "←" : "→"}
      </button>
      {isOpen && (
        <aside className={styles.sidebar}>
          <div className={styles.header}>
            <h2 className={styles.title}>NeoGPT</h2>
            <button className={styles.newChatButton} onClick={onNewConversation}>
              <span className={styles.plusIcon}>+</span>
              New Chat
            </button>
          </div>
          <div className={styles.conversationList}>
            {conversations.length === 0 ? (
              <p className={styles.emptyState}>No conversations yet</p>
            ) : (
              conversations.map((conversation) => (
                <div
                  key={conversation.id}
                  className={`${styles.conversationItem} ${
                    currentConversationId === conversation.id ? styles.active : ""
                  }`}
                >
                  <Link
                    href={`/?conversation=${conversation.id}`}
                    className={styles.conversationLink}
                  >
                    <span className={styles.conversationTitle}>
                      {conversation.title}
                    </span>
                  </Link>
                  <button
                    className={styles.deleteButton}
                    onClick={(e) => {
                      e.preventDefault();
                      onDeleteConversation(conversation.id);
                    }}
                  >
                    ×
                  </button>
                </div>
              ))
            )}
          </div>
          <div className={styles.footer}>
            <div className={styles.footerItem}>Settings</div>
            <div className={styles.footerItem}>Help</div>
          </div>
        </aside>
      )}
    </>
  );
}
