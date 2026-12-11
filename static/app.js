"use strict";

(() => {
  const form = document.getElementById("search-form");
  const queryInput = document.getElementById("query");
  const methodInput = document.getElementById("method");
  const companyInput = document.getElementById("company");
  const relationInput = document.getElementById("relation");
  const relationHelp = document.getElementById("relation-help");
  const searchButton = document.getElementById("search-button");
  const buttonLabel = document.getElementById("search-button-label");
  const results = document.getElementById("results");
  const heading = document.getElementById("results-heading");
  const metadata = document.getElementById("results-meta");
  const announcement = document.getElementById("results-announcement");
  let activeRequest = null;
  let requestNumber = 0;
  let currentRelationMode = "rule_baseline";
  let currentRunState = null;

  function text(value, fallback = "") {
    if (typeof value === "string") return value;
    if (typeof value === "number" && Number.isFinite(value)) return String(value);
    return fallback;
  }

  function element(tag, className, value) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (value !== undefined) node.textContent = text(value);
    return node;
  }

  function count(value) {
    const number = Number(value);
    return Number.isFinite(number) && number >= 0 ? number.toLocaleString() : "—";
  }

  function methodName(method) {
    return method === "tfidf" ? "TF-IDF" : "BM25";
  }

  function safeSourceUrl(value) {
    if (typeof value !== "string") return null;
    try {
      const url = new URL(value);
      return ["http:", "https:"].includes(url.protocol) ? url : null;
    } catch (_) {
      return null;
    }
  }

  async function getJson(path, signal) {
    const response = await fetch(path, { signal, headers: { Accept: "application/json" }, credentials: "same-origin" });
    if (!response.ok) {
      let message = `The search service returned an error (${response.status}).`;
      try {
        const body = await response.json();
        const detail = text(body.error) || text(body.message) || text(body.detail);
        if (detail) message = detail.slice(0, 500);
      } catch (_) {
        // A non-JSON server response must never be rendered as HTML.
      }
      throw new Error(message);
    }
    return response.json();
  }

  function updateRelationControl() {
    const company = companyInput.value;
    relationInput.disabled = !company;
    if (!company) relationInput.value = "";
    relationHelp.textContent = company
      ? `Direction is relative to ${company}. Candidates still require source review.`
      : "Select a company to filter relationship direction.";
  }

  async function loadStatus() {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 15000);
    try {
      const status = await getJson("/api/status", controller.signal);
      const entities = Array.isArray(status.entities) ? status.entities : [];
      const names = [...new Set(entities.map(entity => text(entity && entity.name)).filter(Boolean))].sort((a, b) => a.localeCompare(b));
      for (const name of names) {
        const option = element("option", "", name);
        option.value = name;
        companyInput.append(option);
      }
      document.getElementById("document-count").textContent = count(status.documents);
      document.getElementById("passage-count").textContent = count(status.passages);
      document.getElementById("company-count").textContent = count(names.length);
      const updated = text(status.corpus_updated_at);
      document.getElementById("collection-date").textContent = updated ? `Collection updated ${updated}` : "Local collection · update date unavailable";

      const badge = document.getElementById("dataset-badge");
      const notice = document.getElementById("dataset-notice");
      const title = document.getElementById("dataset-notice-title");
      const detail = document.getElementById("dataset-notice-text");
      currentRelationMode = status.relation_mode === "llm_run" ? "llm_run" : "rule_baseline";
      currentRunState = status.llm_run ? status.llm_run.state : null;
      if (currentRelationMode === "llm_run" && status.llm_run) {
        const run = status.llm_run;
        const runId = text(run.run_id, "unknown run");
        if (run.simulation || run.label_source === "mock") {
          badge.className = "dataset-badge demo";
          badge.textContent = `Simulated run · ${runId}`;
          title.textContent = `Simulated model output · ${text(run.state)}`;
          detail.textContent = run.error || "This demonstration uses scripted extraction and verification responses.";
        } else if (run.state === "complete") {
          badge.className = "dataset-badge";
          badge.textContent = `Precomputed LLM run · ${runId}`;
          title.textContent = "Precomputed LLM-supported relations · local search";
          detail.textContent = `${run.counts.supported_cards} supported relations · ${run.counts.quarantined_cards} held for review. Open a matching passage to inspect the evidence.`;
        } else if (run.state === "complete_empty") {
          badge.className = "dataset-badge";
          badge.textContent = `Precomputed LLM run (0 accepted) · ${runId}`;
          title.textContent = "Precomputed LLM run complete · no accepted relations";
          detail.textContent = "Verification finished with zero accepted LLM-supported relations. Rule candidates are not substituted.";
        } else if (run.state === "incomplete") {
          badge.className = "dataset-badge pending";
          badge.textContent = `Incomplete LLM run · ${runId}`;
          title.textContent = "LLM run is incomplete";
          detail.textContent = "Extraction or verification artifacts are not complete for this run. No rule candidates are shown in place of LLM results.";
        } else {
          badge.className = "dataset-badge demo";
          badge.textContent = `Failed LLM run · ${runId}`;
          notice.classList.add("demo");
          title.textContent = "LLM run integrity check failed";
          detail.textContent = text(run.error, "The configured run failed integrity checks. No rule candidates are shown in place of LLM results.");
        }
      } else if (status.dataset === "demo") {
        badge.className = "dataset-badge demo";
        badge.textContent = "Synthetic demo collection";
        notice.classList.add("demo");
        title.textContent = "Offline demo · synthetic text";
        detail.textContent = "This collection contains synthetic demonstration passages, not verified company disclosures. Use it to explore the software; do not treat its relationships as facts. Search runs locally and does not fetch live web pages.";
      } else if (status.dataset === "official") {
        badge.className = "dataset-badge";
        badge.textContent = "Public-source collection";
        title.textContent = "Real public-source text · local search";
        detail.textContent = "Search uses a local snapshot of public company material, not the live web. Inspect each source and its date. Retrieved passages and rule-generated relationships are research leads, not verified commercial claims.";
      } else {
        badge.className = "dataset-badge pending";
        badge.textContent = "Collection type unavailable";
        title.textContent = "Collection provenance needs checking";
        detail.textContent = "The service did not identify whether this collection contains real or synthetic text. Do not treat its results as verified facts.";
      }
      const limitations = Array.isArray(status.limitations) ? status.limitations.filter(value => typeof value === "string" && value.trim()) : [];
      const list = document.getElementById("limitations-list");
      for (const limitation of limitations) list.append(element("li", "", limitation));
      document.getElementById("limitations-details").hidden = limitations.length === 0;
      updateRelationControl();
    } catch (error) {
      document.getElementById("dataset-badge").textContent = "Collection unavailable";
      document.getElementById("collection-date").textContent = "Could not read the collection summary.";
      document.getElementById("dataset-notice-title").textContent = "Collection provenance is unavailable";
      document.getElementById("dataset-notice-text").textContent = "Keep the local server running and reload this page to check the collection type before interpreting results.";
      const errorNode = document.getElementById("status-error");
      errorNode.hidden = false;
      errorNode.textContent = error.name === "AbortError" ? "The collection summary took too long to load. Please reload the page." : "Could not connect to the collection summary. Check that the local server is running.";
    } finally {
      window.clearTimeout(timer);
    }
  }

  function setBusy(busy) {
    results.setAttribute("aria-busy", String(busy));
    searchButton.disabled = busy;
    searchButton.classList.toggle("is-busy", busy);
    buttonLabel.textContent = busy ? "Searching…" : "Search evidence";
    for (const button of document.querySelectorAll("[data-query]")) button.disabled = busy;
  }

  function showState(title, description, mode = "empty") {
    const state = element("div", `empty-state ${mode}`);
    if (mode === "loading") {
      const spinner = element("div", "loading-line");
      spinner.setAttribute("aria-hidden", "true");
      state.append(spinner);
    }
    state.append(element("h3", "", title), element("p", "", description));
    if (mode === "error") {
      const retry = element("button", "retry-button", "Try again");
      retry.type = "button";
      retry.addEventListener("click", () => form.requestSubmit());
      state.append(retry);
    }
    results.replaceChildren(state);
  }

  function relationCard(relation) {
    const isMock = relation.label_source === "mock" || relation.verification_status === "mock_supported";
    const isLlm = relation.label_source === "llm" || relation.verification_status === "llm_supported" || relation.verification_status === "quarantined";
    const isQuarantined = relation.verification_status === "quarantined";
    const card = element("div", isQuarantined ? "relationship-card quarantined" : "relationship-card");
    const top = element("div", "relationship-topline");
    const labelText = isMock ? "Simulated candidate" : isQuarantined ? "Quarantined candidate" : isLlm ? "Evidence-supported candidate" : "Candidate relationship";
    const badgeClass = isQuarantined ? "review-badge quarantined" : isLlm ? "review-badge llm" : "review-badge";
    let badgeText = "Rule candidate · needs human review";
    if (isMock) badgeText = isQuarantined ? "Simulated · quarantined" : "Simulated verification";
    else if (isLlm) badgeText = text(relation.display_badge, isQuarantined ? "Quarantined · not accepted" : "LLM-supported · precomputed");
    top.append(element("span", "relationship-label", labelText), element("span", badgeClass, badgeText));
    const chain = element("div", "relationship-chain");
    const supplier = element("div", "relationship-entity");
    supplier.append(element("strong", "", text(relation.supplier, "Unspecified company")), element("span", "", "Supplier"));
    const arrow = element("span", "relationship-arrow", "→");
    arrow.setAttribute("aria-hidden", "true");
    const customer = element("div", "relationship-entity");
    customer.append(element("strong", "", text(relation.customer, "Unspecified company")), element("span", "", relation.buyer_review ? "Direct buyer unconfirmed" : "Customer"));
    chain.append(supplier, arrow, customer);
    card.append(top, chain);
    if (relation.buyer_review) card.append(element("p", "relationship-meta", relation.buyer_review));
    if (isMock || isLlm) {
      const metaParts = [];
      const statusLabel = text(relation.event_status_label) || text(relation.event_status);
      if (statusLabel) metaParts.push(`Status: ${statusLabel}`);
      const product = text(relation.product);
      if (product) metaParts.push(`Product: ${product}`);
      const pubDate = text(relation.published_date);
      if (pubDate) metaParts.push(`Date: ${pubDate}`);
      const extModel = text(relation.extractor_model_id);
      const verModel = text(relation.verifier_model_id);
      if (extModel) metaParts.push(`Extractor: ${extModel}`);
      if (verModel) metaParts.push(`Verifier: ${verModel}`);
      if (isQuarantined && text(relation.quarantine_reason)) metaParts.push(`Reason: ${text(relation.quarantine_reason)}`);
      if (metaParts.length) card.append(element("p", "relationship-meta", metaParts.join(" · ")));
    }
    const evidence = text(relation.evidence_quote) || text(relation.evidence);
    if (evidence) card.append(element("p", "relationship-evidence", evidence));
    if (isMock || isLlm) {
      const cardUrl = safeSourceUrl(relation.source_url);
      if (cardUrl) {
        const linkRow = element("p", "relationship-meta");
        const link = element("a", "source-link", cardUrl.href);
        link.href = cardUrl.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        linkRow.append(link);
        card.append(linkRow);
      }
    }
    return card;
  }

  function resultCard(result, index) {
    const card = element("article", "result-card");
    const cardHeader = element("div", "result-card-header");
    const titleWrap = element("div", "result-heading-wrap");
    const rank = element("span", "result-rank", String(index + 1).padStart(2, "0"));
    rank.setAttribute("aria-label", `Result ${index + 1}`);
    titleWrap.append(rank, element("h3", "result-title", text(result.title, "Untitled source")));
    const score = element("div", "score");
    const scoreNumber = Number(result.score);
    score.append(element("span", "", "Relevance"), element("strong", "", Number.isFinite(scoreNumber) ? scoreNumber.toFixed(3) : "—"));
    cardHeader.append(titleWrap, score);
    const details = element("div", "result-metadata");
    details.append(element("span", "company-tag", text(result.company, "Company not specified")), element("span", "source-date", text(result.published_date) ? `Published ${text(result.published_date)}` : "Publication date unavailable"));
    const quote = element("blockquote", "passage-text", text(result.text, "No passage text was returned."));
    const source = element("div", "source-row");
    source.append(element("span", "source-caption", "Source"));
    const url = safeSourceUrl(result.url);
    if (url) {
      const link = element("a", "source-link", url.href);
      link.href = url.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.setAttribute("aria-label", `Open source for ${text(result.title, "this result")} in a new tab`);
      source.append(link);
    } else {
      source.append(element("span", "source-unavailable", "No valid public source URL available"));
    }
    card.append(cardHeader, details, quote, source);
    const relations = Array.isArray(result.relations) ? result.relations.filter(value => value && typeof value === "object") : [];
    const quarantined = Array.isArray(result.quarantined_relations) ? result.quarantined_relations.filter(value => value && typeof value === "object") : [];
    const isLlmResult = result.relation_source === "llm_run" || currentRelationMode === "llm_run";
    if (relations.length) {
      const list = element("div", "relationship-list");
      for (const relation of relations) list.append(relationCard(relation));
      card.append(list);
    } else if (isLlmResult) {
      const emptyNote = currentRunState === "incomplete"
        ? "Verification is incomplete for this run."
        : currentRunState === "failed"
          ? "Run integrity check failed."
          : "This run has no accepted relation for this passage.";
      card.append(element("p", "no-relations", emptyNote));
    } else {
      card.append(element("p", "no-relations", "No rule candidate extracted from this passage. Relevant text alone does not establish a commercial relationship."));
    }
    if (quarantined.length) {
      const wrap = element("details", "quarantine-details");
      const label = quarantined.some(item => item.buyer_review) ? "Direct buyer unconfirmed · review evidence" : "Quarantined candidates in this passage";
      wrap.append(element("summary", "", `${label} (${quarantined.length})`));
      const qList = element("div", "relationship-list");
      for (const item of quarantined) qList.append(relationCard(item));
      wrap.append(qList);
      card.append(wrap);
    }
    return card;
  }

  async function runSearch(event) {
    event.preventDefault();
    const query = queryInput.value.trim();
    if (!query) {
      queryInput.setCustomValidity("Enter a company, product, or business segment.");
      queryInput.reportValidity();
      return;
    }
    queryInput.setCustomValidity("");
    if (activeRequest) activeRequest.abort();
    const controller = new AbortController();
    activeRequest = controller;
    const currentRequest = ++requestNumber;
    const timer = window.setTimeout(() => controller.abort(), 20000);
    const method = methodInput.value === "tfidf" ? "tfidf" : "bm25";
    const params = new URLSearchParams({ q: query, method, limit: "10" });
    if (companyInput.value) {
      params.set("company", companyInput.value);
      if (["upstream", "downstream"].includes(relationInput.value)) params.set("relation", relationInput.value);
    }
    setBusy(true);
    heading.textContent = "Searching the collection";
    metadata.textContent = "";
    announcement.textContent = "Searching for evidence.";
    showState("Finding relevant passages…", "Searching the local collection and keeping the supporting sources attached.", "loading");
    try {
      const response = await getJson(`/api/search?${params.toString()}`, controller.signal);
      if (currentRequest !== requestNumber) return;
      if (!response || !Array.isArray(response.results)) throw new Error("The service returned an unexpected result. Please try again.");
      const matches = response.results.filter(value => value && typeof value === "object");
      const label = `${matches.length} ${matches.length === 1 ? "passage" : "passages"}`;
      const elapsed = Number(response.elapsed_ms);
      heading.textContent = `Results for “${query}”`;
      metadata.textContent = `${label} · ${methodName(method)}${Number.isFinite(elapsed) ? ` · ${elapsed < 1000 ? `${Math.round(elapsed)} ms` : `${(elapsed / 1000).toFixed(2)} s`}` : ""}`;
      announcement.textContent = `${label} found for ${query}.`;
      if (!matches.length) {
        showState("No matching evidence found", "Try broader product terms, a different company, or remove the relationship filter. No result does not mean a commercial relationship does not exist.");
      } else {
        const fragment = document.createDocumentFragment();
        fragment.append(element("p", "results-score-note", "Relevance scores rank passages within this search. They are not confidence scores and should not be compared across retrieval methods."));
        matches.forEach((result, index) => fragment.append(resultCard(result, index)));
        results.replaceChildren(fragment);
      }
    } catch (error) {
      if (currentRequest !== requestNumber) return;
      heading.textContent = "Search could not finish";
      metadata.textContent = "";
      const message = error.name === "AbortError" ? "The search took too long. Check that the local server is running, then try again." : error instanceof TypeError ? "Could not reach the local search service. Check that the server is running and try again." : text(error.message, "Something went wrong while searching. Please try again.");
      showState("Unable to load evidence", message, "error");
      announcement.textContent = message;
    } finally {
      window.clearTimeout(timer);
      if (currentRequest === requestNumber) {
        setBusy(false);
        activeRequest = null;
      }
    }
  }

  form.addEventListener("submit", runSearch);
  companyInput.addEventListener("change", updateRelationControl);
  queryInput.addEventListener("input", () => queryInput.setCustomValidity(""));
  for (const button of document.querySelectorAll("[data-query]")) {
    button.addEventListener("click", () => {
      queryInput.value = button.dataset.query || "";
      queryInput.setCustomValidity("");
      companyInput.value = "";
      updateRelationControl();
      form.requestSubmit();
    });
  }
  loadStatus();
})();
