export function positiveIntegerSetting(rawValue: string | undefined, fallback: number): number {
  if (rawValue === undefined || rawValue.trim() === "") return fallback;
  const value = Number(rawValue);
  return Number.isSafeInteger(value) && value > 0 ? value : fallback;
}
