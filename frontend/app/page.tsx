"use client";

import React, { useState, useEffect, useCallback, useMemo, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import styles from "./page.module.css";
import Sidebar from "@/components/Sidebar";
import ChatArea from "@/components/ChatArea";
import Header from "@/components/Header";

interface Conversation {
  id: number;
  title: string;
  updated_at: string;
}

function HomeContent() {
  const searchParams = useSearchParams();
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [currentConversationId, setCurrentConversationId] = useState<number | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [selectedPersona, setSelectedPersona] = useState("assistant");
  const [selectedModel, setSelectedModel] = useState("gpt2");
  const [isDarkMode, setIsDarkMode] = useState(true);

  // Load conversations on mount
  useEffect(() => {
    loadConversations();
  }, []);

  // Sync conversation ID from URL on mount
  useEffect(() => {
    const convId = searchParams.get("conversation");
    if (convId) {
      const id = parseInt(convId, 10);
      if (!isNaN(id)) {
        setCurrentConversationId(id);
      }
    }
  }, [searchParams]);

  const loadConversations = async () => {
    try {
      const response = await fetch("/api/conversations");
      if (response.ok) {
        const data = await response.json();
        setConversations(data);
      }
    } catch (error) {
      console.error("Failed to load conversations:", error);
    }
  };

  const createNewConversation = async () => {
    try {
      const response = await fetch("/api/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: "New Chat",
          persona: selectedPersona,
          model: selectedModel,
        }),
      });
      if (response.ok) {
        const conversation = await response.json();
        setConversations([conversation, ...conversations]);
        setCurrentConversationId(conversation.id);
        // Update URL
        window.history.pushState(null, "", `?conversation=${conversation.id}`);
      }
    } catch (error) {
      console.error("Failed to create conversation:", error);
    }
  };

  const selectConversation = useCallback((conversationId: number) => {
    console.log("selectConversation called with:", conversationId);
    setCurrentConversationId(conversationId);
    // Update URL
    window.history.pushState(null, "", `?conversation=${conversationId}`);
  }, []);

  const sendMessage = async (content: string) => {
    if (!content.trim()) return;

    setIsLoading(true);

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: content,
          conversation_id: currentConversationId,
          persona: selectedPersona,
          model: selectedModel,
          stream: true,
          search_enabled: true,
        }),
      });

      if (!response.ok) {
        console.error("Failed to send message:", response.statusText);
      }
    } catch (error) {
      console.error("Failed to send message:", error);
    } finally {
      setIsLoading(false);
    }
  };

  const deleteConversation = async (conversationId: number) => {
    try {
      const response = await fetch(`/api/conversations/${conversationId}`, {
        method: "DELETE",
      });
      if (response.ok) {
        setConversations((prev) => prev.filter((c) => c.id !== conversationId));
        if (currentConversationId === conversationId) {
          setCurrentConversationId(null);
        }
      }
    } catch (error) {
      console.error("Failed to delete conversation:", error);
    }
  };

  return (
    <div className={`${styles.container} ${isDarkMode ? styles.dark : styles.light}`}>
      <Sidebar
        conversations={conversations}
        currentConversationId={currentConversationId}
        onSelectConversation={selectConversation}
        onNewConversation={createNewConversation}
        onDeleteConversation={deleteConversation}
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen(!sidebarOpen)}
      />
      <main className={styles.main}>
        <Header
          persona={selectedPersona}
          model={selectedModel}
          onPersonaChange={setSelectedPersona}
          onModelChange={setSelectedModel}
          isDarkMode={isDarkMode}
          onThemeToggle={() => setIsDarkMode(!isDarkMode)}
        />
        <ChatArea
          key={currentConversationId}
          conversationId={currentConversationId}
          isLoading={isLoading}
          onSendMessage={sendMessage}
        />
      </main>
    </div>
  );
}

export default function Home() {
  return (
    <Suspense fallback={<div>Loading...</div>}>
      <HomeContent />
    </Suspense>
  );
}
