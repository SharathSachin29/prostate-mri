import React from "react";
import { AlertTriangle } from "lucide-react";

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  State
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || "Unexpected UI error" };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="p-6 m-6 rounded-lg border border-rose-500/40 bg-rose-500/10 text-rose-200">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <AlertTriangle className="w-5 h-5" />
            Workstation Panel Error
          </div>
          <p className="text-xs mt-2 font-mono">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: "" })}
            className="mt-3 px-3 py-1.5 text-xs rounded bg-rose-600 text-white hover:bg-rose-500"
          >
            Recover Panel
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
