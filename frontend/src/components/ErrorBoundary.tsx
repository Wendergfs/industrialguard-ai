import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("IndustrialGuard UI error", error.name, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="grid min-h-screen place-items-center bg-ink p-6 text-slate-100">
          <div className="panel-card max-w-md p-8 text-center">
            <AlertTriangle className="mx-auto mb-4 text-alert" size={34} />
            <h1 className="text-xl font-semibold">This view could not be displayed</h1>
            <p className="mt-2 text-sm text-slate-400">The page hit an unexpected UI error.</p>
            <button className="button-primary mt-6" onClick={() => window.location.reload()}>
              <RotateCcw size={16} /> Reload application
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
