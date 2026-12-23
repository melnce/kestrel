import { expect, test } from "@playwright/test";
import { lastRoundCursor, lastRoundCursorAtEnd } from "../src/history.ts";

test("lastRoundCursorAtEnd points at the final step of the last round", () => {
  const history = [
    { round: 1, start: "", plans: [[], []], accepted: [0, 0], steps: [{ label: "a", view: {} as never }] },
    {
      round: 2,
      start: "",
      plans: [[], []],
      accepted: [0, 0],
      steps: [
        { label: "b0", view: {} as never },
        { label: "b1", view: {} as never },
        { label: "b2", view: {} as never },
      ],
    },
  ];
  expect(lastRoundCursor(history)).toEqual({ roundIndex: 1, stepIndex: 0 });
  expect(lastRoundCursorAtEnd(history)).toEqual({ roundIndex: 1, stepIndex: 2 });
});

test("lastRoundCursorAtEnd skips a trailing round-begins step", () => {
  const history = [
    {
      round: 1,
      start: "",
      plans: [[], []],
      accepted: [0, 0],
      steps: [
        { label: "combat L0 S0: hit", view: {} as never },
        { label: "round 2 begins", view: {} as never },
      ],
    },
  ];
  expect(lastRoundCursorAtEnd(history)).toEqual({ roundIndex: 0, stepIndex: 0 });
});