// A small log of what the live demo did: device, load steps, resizes, GPU errors. It is shown under
// Settings > Diagnostics with a copy button, so that a problem on a device without developer tools
// (a phone) can be reported. Every entry is also kept in localStorage: if the page freezes, the
// log of that session is still there after a reload, as the previous session.

const KEY = "pvw-diagnostics";
const MAX_ENTRIES = 300;

type Listener = () => void;

class Diagnostics {
  readonly started = performance.now();
  readonly entries: string[] = [];
  readonly previous: string[];
  private listeners = new Set<Listener>();

  constructor() {
    let previous: string[] = [];
    try {
      previous = JSON.parse(localStorage.getItem(KEY) ?? "[]");
      localStorage.removeItem(KEY);
    } catch {
      // No storage (private mode): the log lives in this page only.
    }
    this.previous = previous;
  }

  log(message: string) {
    const t = ((performance.now() - this.started) / 1000).toFixed(2).padStart(7);
    this.entries.push(`${t} s  ${message}`);
    if (this.entries.length > MAX_ENTRIES) this.entries.splice(0, this.entries.length - MAX_ENTRIES);
    try {
      localStorage.setItem(KEY, JSON.stringify(this.entries));
    } catch {
      // Storage full or unavailable.
    }
    for (const l of this.listeners) l();
  }

  subscribe(listener: Listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  text() {
    const parts = [this.entries.join("\n")];
    if (this.previous.length) parts.push("--- previous session ---", this.previous.join("\n"));
    return parts.join("\n");
  }
}

export const diagnostics = typeof window !== "undefined" ? new Diagnostics() : null;
export const logDiagnostic = (message: string) => diagnostics?.log(message);
