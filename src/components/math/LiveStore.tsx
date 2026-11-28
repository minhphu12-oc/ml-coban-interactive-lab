"use client";

import { createContext, useContext, useState, useSyncExternalStore, type ReactNode } from "react";

/**
 * A tiny external store shared by a lesson: the lab publishes live values
 * (η, θ, J, …) and the active token; formulas and stat panels subscribe.
 * Using an external store keeps 60fps labs from re-rendering the whole lesson.
 */
type Snapshot = { values: Record<string, string>; active: string | null };

export type LiveStore = {
  get: () => Snapshot;
  subscribe: (fn: () => void) => () => void;
  setValues: (v: Record<string, string>) => void;
  setActive: (key: string | null) => void;
};

function createLiveStore(): LiveStore {
  let snap: Snapshot = { values: {}, active: null };
  const subs = new Set<() => void>();
  const emit = () => subs.forEach((fn) => fn());
  return {
    get: () => snap,
    subscribe: (fn) => {
      subs.add(fn);
      return () => subs.delete(fn);
    },
    setValues: (v) => {
      const changed = Object.keys(v).some((k) => snap.values[k] !== v[k]);
      if (!changed) return;
      snap = { ...snap, values: { ...snap.values, ...v } };
      emit();
    },
    setActive: (key) => {
      if (snap.active === key) return;
      snap = { ...snap, active: key };
      emit();
    },
  };
}

const fallback = createLiveStore();
const Ctx = createContext<LiveStore>(fallback);

export function LiveProvider({ children }: { children: ReactNode }) {
  const [store] = useState(createLiveStore);
  return <Ctx.Provider value={store}>{children}</Ctx.Provider>;
}

export function useLiveStore() {
  return useContext(Ctx);
}

const emptyServer: Snapshot = { values: {}, active: null };

export function useLiveSnapshot(): Snapshot {
  const store = useLiveStore();
  return useSyncExternalStore(store.subscribe, store.get, () => emptyServer);
}

export function useActiveToken(): string | null {
  return useLiveSnapshot().active;
}
