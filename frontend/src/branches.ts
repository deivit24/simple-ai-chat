// Conversations are trees: each message points at the one it follows (`parent_id`). Editing a
// question or regenerating a reply adds a sibling. The thread shows one path from the root,
// picking at each fork the sibling chosen with the `< 2/3 >` arrows, or else the one that
// leads to the newest message (the server continues that branch by default too).
import type { ChatMessage } from "./api";

const ROOT = "";
// For each fork (the parent's id, "" for the first messages), the child picked by the user.
export type Choices = Record<string, string>;

export const forkKey = (m: Pick<ChatMessage, "parent_id">) => m.parent_id ?? ROOT;

export function childrenByParent(messages: ChatMessage[]): Map<string, ChatMessage[]> {
  const children = new Map<string, ChatMessage[]>();
  for (const m of messages) {
    const siblings = children.get(forkKey(m));
    if (siblings) siblings.push(m);
    else children.set(forkKey(m), [m]);
  }
  for (const siblings of children.values()) {
    siblings.sort((a, b) => a.created_at.localeCompare(b.created_at));
  }
  return children;
}

// The path shown: from the root down, at each fork the chosen child or the newest branch.
export function currentPath(messages: ChatMessage[], choices: Choices): ChatMessage[] {
  const children = childrenByParent(messages);
  const newest = new Map<string, string>(); // id -> newest created_at in its subtree
  const newestUnder = (m: ChatMessage): string => {
    const known = newest.get(m.id);
    if (known !== undefined) return known;
    let latest = m.created_at;
    for (const child of children.get(m.id) ?? []) {
      const under = newestUnder(child);
      if (under > latest) latest = under;
    }
    newest.set(m.id, latest);
    return latest;
  };
  const path: ChatMessage[] = [];
  const seen = new Set<string>();
  let key = ROOT;
  for (;;) {
    const kids = children.get(key);
    if (!kids?.length) return path;
    const pick =
      kids.find((m) => m.id === choices[key]) ??
      kids.reduce((best, m) => (newestUnder(m) > newestUnder(best) ? m : best));
    if (seen.has(pick.id)) return path; // never loops, even on bad data
    seen.add(pick.id);
    path.push(pick);
    key = pick.id;
  }
}

// Where `m` sits among its siblings: [index, count].
export function siblingPosition(
  children: Map<string, ChatMessage[]>,
  m: ChatMessage,
): [number, number] {
  const siblings = children.get(forkKey(m)) ?? [m];
  return [siblings.findIndex((s) => s.id === m.id), siblings.length];
}

// Replace a temporary id (a draft shown before the server answers) everywhere.
export function renameMessage(messages: ChatMessage[], from: string, to: string): ChatMessage[] {
  return messages.map((m) => {
    if (m.id !== from && m.parent_id !== from) return m;
    return { ...m, id: m.id === from ? to : m.id, parent_id: m.parent_id === from ? to : m.parent_id };
  });
}

export function renameChoice(choices: Choices, from: string, to: string): Choices {
  const next: Choices = {};
  for (const [key, value] of Object.entries(choices)) {
    next[key === from ? to : key] = value === from ? to : value;
  }
  return next;
}
