import { createContext, useCallback, useContext, useState, type ReactNode } from "react";

interface Tip {
  x: number;
  y: number;
  content: ReactNode;
}

const TipContext = createContext<(tip: Tip | null) => void>(() => {});

export function TooltipLayer({ children }: { children: ReactNode }) {
  const [tip, setTip] = useState<Tip | null>(null);
  return (
    <TipContext.Provider value={setTip}>
      {children}
      {tip && (
        <div
          className="tooltip"
          role="tooltip"
          style={{
            left: Math.min(tip.x + 14, window.innerWidth - 380),
            top: tip.y + 16,
          }}
        >
          {tip.content}
        </div>
      )}
    </TipContext.Provider>
  );
}

/** Props that show ``content`` in a tooltip while the pointer is over an element. */
export function useTip() {
  const setTip = useContext(TipContext);
  return useCallback(
    (content: ReactNode) => ({
      onMouseMove: (e: React.MouseEvent) => setTip({ x: e.clientX, y: e.clientY, content }),
      onMouseLeave: () => setTip(null),
    }),
    [setTip],
  );
}
