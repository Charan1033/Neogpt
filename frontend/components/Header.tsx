"use client";

import React from "react";
import styles from "./Header.module.css";

interface HeaderProps {
  persona: string;
  model: string;
  onPersonaChange: (persona: string) => void;
  onModelChange: (model: string) => void;
  isDarkMode: boolean;
  onThemeToggle: () => void;
}

export default function Header({
  persona,
  model,
  onPersonaChange,
  onModelChange,
  isDarkMode,
  onThemeToggle,
}: HeaderProps) {
  const personas = [
    { id: "assistant", name: "Assistant" },
    { id: "coder", name: "Code Assistant" },
    { id: "researcher", name: "Researcher" },
  ];

  const models = [
    { id: "gpt2", name: "GPT-2" },
    { id: "gpt2-medium", name: "GPT-2 Medium" },
  ];

  return (
    <header className={styles.header}>
      <div className={styles.left}>
        <select
          className={styles.select}
          value={persona}
          onChange={(e) => onPersonaChange(e.target.value)}
        >
          {personas.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
        <select
          className={styles.select}
          value={model}
          onChange={(e) => onModelChange(e.target.value)}
        >
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name}
            </option>
          ))}
        </select>
      </div>
      <div className={styles.right}>
        <button className={styles.iconButton} onClick={onThemeToggle}>
          {isDarkMode ? "☀️" : "🌙"}
        </button>
      </div>
    </header>
  );
}
