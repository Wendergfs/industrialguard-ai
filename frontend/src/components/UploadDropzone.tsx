import { useRef, useState } from "react";
import { FileImage, FolderOpen, UploadCloud } from "lucide-react";

const IMAGE_TYPES: Record<string, string> = {
  ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".bmp": "image/bmp",
  ".tif": "image/tiff", ".tiff": "image/tiff", ".webp": "image/webp",
};
const ACCEPTED_EXTENSIONS = Object.keys(IMAGE_TYPES);

export interface UploadIssue {
  filename: string;
  message: string;
}

export interface ValidationResult {
  accepted: File[];
  issues: UploadIssue[];
}

export async function validateImageFiles(
  files: File[],
  options: { multiple: boolean; maxFiles: number; maxSizeMb: number; maxDimension?: number },
): Promise<ValidationResult> {
  const accepted: File[] = [];
  const issues: UploadIssue[] = [];
  const limit = options.multiple ? options.maxFiles : 1;
  for (const file of files) {
    if (accepted.length >= limit) {
      issues.push({ filename: file.name, message: "File was not added because the selection limit was reached." });
      continue;
    }
    const extension = "." + (file.name.split(".").pop() ?? "").toLowerCase();
    if (!IMAGE_TYPES[extension] || file.type !== IMAGE_TYPES[extension]) {
      issues.push({ filename: file.name, message: "Choose a supported image file (JPEG, PNG, BMP, TIFF, or WebP)." });
      continue;
    }
    if (file.size === 0) {
      issues.push({ filename: file.name, message: "This file is empty." });
      continue;
    }
    if (file.size > options.maxSizeMb * 1024 * 1024) {
      issues.push({ filename: file.name, message: "File exceeds the " + options.maxSizeMb + " MB limit." });
      continue;
    }
    if (typeof createImageBitmap === "function") {
      try {
        const bitmap = await createImageBitmap(file);
        const maxDimension = options.maxDimension ?? 4096;
        const tooLarge = Math.max(bitmap.width, bitmap.height) > maxDimension;
        bitmap.close();
        if (tooLarge) {
          issues.push({ filename: file.name, message: `Image dimensions exceed ${maxDimension} pixels on one side.` });
          continue;
        }
      } catch {
        issues.push({ filename: file.name, message: "The image preview could not be decoded." });
        continue;
      }
    }
    accepted.push(file);
  }
  return { accepted, issues };
}

export function UploadDropzone({
  multiple,
  maxFiles,
  maxSizeMb = 10,
  maxDimension = 4096,
  files,
  onChange,
}: {
  multiple: boolean;
  maxFiles: number;
  maxSizeMb?: number;
  maxDimension?: number;
  files: File[];
  onChange: (files: File[], issues: UploadIssue[]) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [validating, setValidating] = useState(false);

  async function acceptSelection(fileList: FileList | File[] | null) {
    if (!fileList) return;
    setValidating(true);
    const result = await validateImageFiles(Array.from(fileList), { multiple, maxFiles, maxSizeMb, maxDimension });
    onChange(multiple ? [...files, ...result.accepted].slice(0, maxFiles) : result.accepted, result.issues);
    setValidating(false);
    if (inputRef.current) inputRef.current.value = "";
  }

  return (
    <div
      onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        void acceptSelection(event.dataTransfer.files);
      }}
      className={"dropzone " + (dragging ? "dropzone-active" : "")}
    >
      <input
        ref={inputRef}
        aria-label="Select image files"
        className="sr-only"
        type="file"
        accept={ACCEPTED_EXTENSIONS.join(",")}
        multiple={multiple}
        onChange={(event) => void acceptSelection(event.target.files)}
      />
      <div className="mx-auto grid size-14 place-items-center rounded-2xl border border-electric/20 bg-electric/10 text-electric">
        {dragging ? <UploadCloud size={25} /> : <FileImage size={24} />}
      </div>
      <h3 className="mt-4 text-sm font-semibold text-slate-100">
        {dragging ? "Drop images to add them" : "Drag and drop image files"}
      </h3>
      <p className="mt-1.5 text-xs text-slate-500">or browse your device · JPG, PNG, BMP, TIFF, WebP · up to {maxSizeMb} MB each</p>
      <button
        type="button"
        className="button-secondary mt-5"
        onClick={() => inputRef.current?.click()}
        disabled={validating}
      >
        <FolderOpen size={15} /> {validating ? "Validating…" : "Browse files"}
      </button>
      <p className="mt-3 text-[10px] text-slate-600">Files are sent to the configured IndustrialGuard API and are not retained by this dashboard.</p>
    </div>
  );
}
