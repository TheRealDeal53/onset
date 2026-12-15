"use client";
// A local "account": which profile is active in this browser. There is no server and no password:
// "demo" is a sample athlete with pre-filled history so the dashboard has something to show;
// "local" is you, with your own history. Everything stays in localStorage.
import { useSyncExternalStore } from "react";
import { demoHistory, replaceHistory, readHistoryFor, ACCOUNT_EVENT } from "./history";

export type Account = "demo" | "local";
const KEY = "onset.session";

const subscribe = (cb: () => void) => {
  window.addEventListener(ACCOUNT_EVENT, cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(ACCOUNT_EVENT, cb);
    window.removeEventListener("storage", cb);
  };
};
const read = (): Account | null => {
  const v = window.localStorage.getItem(KEY);
  return v === "demo" || v === "local" ? v : null;
};
export const useAccount = () => useSyncExternalStore(subscribe, read, () => null);
export const currentAccount = (): Account | null => (typeof window === "undefined" ? null : read());

export function signIn(a: Account) {
  window.localStorage.setItem(KEY, a);
  // the demo athlete always has a few weeks of sample sets to look at
  if (a === "demo" && readHistoryFor("demo").length === 0) replaceHistory("demo", demoHistory());
  window.dispatchEvent(new Event(ACCOUNT_EVENT));
}

export function signOut() {
  window.localStorage.removeItem(KEY);
  window.dispatchEvent(new Event(ACCOUNT_EVENT));
}

export const ACCOUNT_NAME: Record<Account, string> = { demo: "Demo athlete", local: "You" };
