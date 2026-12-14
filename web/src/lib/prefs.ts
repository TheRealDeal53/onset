"use client";
// Small persisted preferences (voice, grading). localStorage only; nothing leaves the device.

import { useCallback, useSyncExternalStore } from "react";

const EVENT = "onset-prefs";
const subscribe = (cb: () => void) => {
  window.addEventListener(EVENT, cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(EVENT, cb);
    window.removeEventListener("storage", cb);
  };
};

export function usePref(key: string, fallback: boolean): [boolean, (v: boolean) => void] {
  const raw = useSyncExternalStore(subscribe, () => localStorage.getItem(`onset.${key}`), () => null);
  const value = raw === null ? fallback : raw === "1";
  const set = useCallback((v: boolean) => {
    try {
      localStorage.setItem(`onset.${key}`, v ? "1" : "0");
    } catch {
      /* private mode: keep the default */
    }
    window.dispatchEvent(new Event(EVENT));
  }, [key]);
  return [value, set];
}
