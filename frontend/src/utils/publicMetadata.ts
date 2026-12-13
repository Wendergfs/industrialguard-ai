const sensitiveKey = /(?:path|root|directory|file|secret|token|credential|password|uri|location)/i;
const absoluteLocation = /^(?:[A-Za-z]:[\\/]|\\\\|\/)/;

export function publicMetadataEntries(metadata: Record<string, string | number>): Array<[string, string | number]> {
  return Object.entries(metadata).filter(([key, value]) => !sensitiveKey.test(key) && !(typeof value === "string" && absoluteLocation.test(value.trim())));
}
