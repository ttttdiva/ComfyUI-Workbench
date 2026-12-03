import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import App from "./App";
import { createFakeApiClient } from "./api/fakeClient";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

describe("Advanced identity surface", () => {
  it("keeps Core Image tools behind the grouped Advanced destination", async () => {
    const user = userEvent.setup();
    render(<App {...createSimulationAppProps()} apiClient={createFakeApiClient()} />);
    expect(screen.queryByRole("button", { name: /^Core image$/i })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^(詳細設定|Advanced)$/i }));
    await user.click(document.querySelector<HTMLButtonElement>("#advanced-tab-identity")!);
    expect(screen.getByRole("heading", { name: /^(詳細設定|Advanced)$/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /Identity/i })).toHaveAttribute("aria-selected", "true");
  });
});
