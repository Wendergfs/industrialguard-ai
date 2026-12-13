import type { LucideIcon } from "lucide-react";
import { ArrowDownRight, ArrowUpRight } from "lucide-react";

export function StatCard({
  label,
  value,
  detail,
  icon: Icon,
  tone = "blue",
}: {
  label: string;
  value: string;
  detail?: string;
  icon: LucideIcon;
  tone?: "blue" | "mint" | "rose" | "violet";
}) {
  const iconTone = {
    blue: "text-electric bg-electric/10",
    mint: "text-mint bg-mint/10",
    rose: "text-alert bg-alert/10",
    violet: "text-violet-300 bg-violet-400/10",
  }[tone];
  return (
    <article className="panel-card stat-card">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium text-slate-400">{label}</p>
          <p className="mt-3 text-2xl font-semibold tracking-tight text-white tabular-nums">{value}</p>
        </div>
        <div className={"grid size-10 place-items-center rounded-xl " + iconTone}>
          <Icon size={19} />
        </div>
      </div>
      {detail && (
        <p className="mt-4 flex items-center gap-1 text-[11px] text-slate-500">
          {tone === "mint" ? <ArrowUpRight size={13} className="text-mint" /> : <ArrowDownRight size={13} className="text-slate-500" />}
          {detail}
        </p>
      )}
    </article>
  );
}
