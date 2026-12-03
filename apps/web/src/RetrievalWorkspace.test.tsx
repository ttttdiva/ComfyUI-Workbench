import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { RetrievalWorkspace } from "./RetrievalWorkspace";
import { createFakeRetrievalApiClient, RetrievalApiError } from "./api/retrievalClient";

describe("RetrievalWorkspace", () => {
  it("renders dense Search tabs, scoped filters, human provenance, and stable load-more", async () => {
    const user = userEvent.setup();
    render(<RetrievalWorkspace apiClient={createFakeRetrievalApiClient()} />);
    expect(screen.getByRole("tab", { name: "Search" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("complementary", { name: "Retrieval filters" })).toBeInTheDocument();
    expect((await screen.findAllByRole("article", { name: /Retrieval result/i })).length).toBeGreaterThan(0);
    expect(screen.getAllByText("Portrait composition").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Primary character identity").length).toBeGreaterThan(0);
    await user.click(screen.getByRole("button", { name: "Load more" }));
    await waitFor(() => expect(screen.getAllByRole("article", { name: /Retrieval result/i })).toHaveLength(3));
  });

  it("switches to analytics and shows explicit definition/as-of/status rollups", async () => {
    const user = userEvent.setup();
    render(<RetrievalWorkspace apiClient={createFakeRetrievalApiClient()} />);
    await user.click(screen.getByRole("tab", { name: "Analytics" }));
    expect(await screen.findByTestId("retrieval-analytics-panel")).toBeInTheDocument();
    expect(screen.getByText(/Definition analytics\.v1/)).toBeInTheDocument();
    expect(screen.getByText("Quarantined")).toBeInTheDocument();
    expect(screen.getByText(/Distinct reviewed cases excluding failed/)).toBeInTheDocument();
  });

  it("applies decision and score filters without displaying raw paths", async () => {
    const user = userEvent.setup();
    const api = createFakeRetrievalApiClient();
    render(<RetrievalWorkspace apiClient={api} />);
    await screen.findAllByRole("article", { name: /Retrieval result/i });
    await user.type(screen.getByLabelText("Decision"), "Reject");
    await user.type(screen.getByLabelText("Score min"), "0.1");
    await user.click(screen.getByRole("button", { name: "Apply filters" }));
    await waitFor(() => expect(screen.getByText("Reject")).toBeInTheDocument());
    expect(screen.queryByText(/C:\\|\\private\\|token=/i)).not.toBeInTheDocument();
  });

  it("renders a stale cursor error with a safe reload action", async () => {
    const user = userEvent.setup();
    const api = createFakeRetrievalApiClient();
    vi.spyOn(api, "search").mockRejectedValueOnce(new RetrievalApiError(412, "stale_cursor", "The retrieval result changed; reload the search.", true));
    render(<RetrievalWorkspace apiClient={api} />);
    expect(await screen.findByRole("alert")).toHaveTextContent(/reload the search/i);
    expect(screen.getByRole("button", { name: "Reload search" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reload search" }));
  });

  it("keeps mobile sheet semantics and no raw JSON/details surface", async () => {
    render(<RetrievalWorkspace apiClient={createFakeRetrievalApiClient()} />);
    await screen.findAllByRole("article", { name: /Retrieval result/i });
    expect(screen.getByTestId("retrieval-workspace")).toHaveAttribute("data-layout", "desktop-split-mobile-sheet");
    expect(screen.getByText("Filters")).toBeInTheDocument();
    expect(screen.queryByText(/\{.*caseId/i)).not.toBeInTheDocument();
    expect(within(screen.getByRole("complementary", { name: "Retrieval filters" })).getByLabelText("Stage")).toBeInTheDocument();
  });
});
