import urllib.request
import urllib.parse
import json
import ssl
import sys
import time

BASE_URL = "https://api.finsightai.space/api"
ctx = ssl.create_default_context()

def test_endpoint(name, method, path, data=None, timeout=60):
    url = f"{BASE_URL}{path}"
    print(f"\n" + "="*60)
    print(f"TEST: {name}")
    print(f"HTTP: {method} {url}")
    headers = {
        "Content-Type": "application/json",
        "Origin": "https://finsightai.space",
        "User-Agent": "Mozilla/5.0"
    }
    body = json.dumps(data).encode("utf-8") if data else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    start_t = time.time()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
            elapsed = time.time() - start_t
            content = resp.read().decode("utf-8", errors="replace")
            print(f"Status: {resp.status} (in {elapsed:.2f}s)")
            # Print parsed answer if present, else snippet
            try:
                parsed = json.loads(content)
                if "response" in parsed:
                    print(f"Agent Response:\n{parsed['response'][:400]}...")
                elif "answer" in parsed:
                    print(f"Answer:\n{parsed['answer'][:400]}...")
                else:
                    print(f"Response Body:\n{content[:400]}...")
            except Exception:
                print(f"Response:\n{content[:400]}...")
            return {"status": resp.status, "content": content, "success": True, "elapsed": elapsed}
    except urllib.error.HTTPError as e:
        elapsed = time.time() - start_t
        err_content = e.read().decode("utf-8", errors="replace")
        print(f"HTTPError {e.code} (in {elapsed:.2f}s): {err_content}")
        return {"status": e.code, "error": err_content, "success": False, "elapsed": elapsed}
    except Exception as e:
        elapsed = time.time() - start_t
        print(f"Exception (in {elapsed:.2f}s): {e}")
        return {"error": str(e), "success": False, "elapsed": elapsed}

def test_upload(filename, content_bytes, expected_status=200):
    url = f"{BASE_URL}/research/upload"
    print(f"\n" + "="*60)
    print(f"TEST: Upload {filename}")
    print(f"HTTP: POST {url}")
    boundary = "----WebKitFormBoundaryTest12345"
    body = bytearray()
    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8"))
    body.extend(b'Content-Type: application/pdf\r\n\r\n')
    body.extend(content_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Origin": "https://finsightai.space",
        "User-Agent": "Mozilla/5.0"
    }
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    start_t = time.time()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
            elapsed = time.time() - start_t
            content = resp.read().decode("utf-8", errors="replace")
            print(f"Status: {resp.status} (in {elapsed:.2f}s)")
            print(f"Response: {content}")
            return {"status": resp.status, "content": content, "success": True, "elapsed": elapsed}
    except urllib.error.HTTPError as e:
        elapsed = time.time() - start_t
        err_content = e.read().decode("utf-8", errors="replace")
        print(f"HTTPError {e.code} (in {elapsed:.2f}s): {err_content}")
        # If we expected an error (e.g., 400 for empty PDF), mark as passed
        is_expected = (e.code == expected_status)
        return {"status": e.code, "error": err_content, "success": is_expected, "elapsed": elapsed}
    except Exception as e:
        elapsed = time.time() - start_t
        print(f"Exception (in {elapsed:.2f}s): {e}")
        return {"error": str(e), "success": False, "elapsed": elapsed}

def run_suite():
    results = {}
    
    # 1. Base Health
    results["root"] = test_endpoint("1. Backend Root Health", "GET", "/")
    results["test"] = test_endpoint("2. Frontend Connectivity Ping", "GET", "/test")
    
    # 2. Chat Greetings
    results["chat_greeting"] = test_endpoint("3. Chat Greeting (Smalltalk)", "POST", "/chat", {"query": "hello"})
    
    # 3. LLM Reasoning (No Tool)
    results["chat_reasoning"] = test_endpoint(
        "4. LLM Finance Reasoning (No Tool)", "POST", "/chat",
        {"query": "What is free cash flow and why is it important?"}
    )
    
    # 4. Tool: Stock Price
    results["tool_price"] = test_endpoint(
        "5. Tool: get_stock_price (AAPL)", "POST", "/chat",
        {"query": "What is the current stock price and P/E of AAPL?"}
    )

    # 5. Tool: Stock History
    results["tool_history"] = test_endpoint(
        "6. Tool: get_stock_history (MSFT)", "POST", "/chat",
        {"query": "Show historical price performance for MSFT for 1mo"}
    )

    # 6. Tool: Compare Stocks
    results["tool_compare"] = test_endpoint(
        "7. Tool: compare_stocks (AAPL, MSFT)", "POST", "/chat",
        {"query": "Compare AAPL and MSFT side by side"}
    )

    # 7. Tool: Company News
    results["tool_news"] = test_endpoint(
        "8. Tool: get_company_news (NVDA)", "POST", "/chat",
        {"query": "Get recent company news headlines for NVDA"}
    )

    # 8. Tool: Analyst Recommendations
    results["tool_analyst"] = test_endpoint(
        "9. Tool: get_analyst_recommendations (TSLA)", "POST", "/chat",
        {"query": "Get latest analyst recommendations for TSLA"}
    )

    # 9. Tool: SQL Database Query
    results["tool_sql"] = test_endpoint(
        "10. Tool: query_financial_database", "POST", "/chat",
        {"query": "Query the financial database to find Infosys revenue in 2024 from company_financials table"}
    )

    # 10. Tool: Revenue Breakdown
    results["tool_breakdown"] = test_endpoint(
        "11. Tool: get_revenue_breakdown", "POST", "/chat",
        {"query": "Show me the revenue breakdown for Infosys in 2024"}
    )

    # 11. Tool: Document Search (RAG in Chat)
    results["tool_doc_search"] = test_endpoint(
        "12. Tool: search_uploaded_documents (RAG in Chat)", "POST", "/chat",
        {"query": "Search the uploaded documents for Infosys business segments and total revenue"}
    )

    # 12. Upload: Empty PDF (Guard Check -> expects 400 rejection)
    empty_pdf = b"%PDF-1.4\n1 0 obj<<>>endobj\nxref\n0 2\n0000000000 65535 f\n0000000009 00000 n\ntrailer<<>>startxref\n25\n%%EOF"
    results["upload_empty_guard"] = test_upload("empty_scanned.pdf", empty_pdf, expected_status=400)

    # 13. Upload: Valid Text PDF
    valid_text_pdf = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>
endobj
4 0 obj
<< /Length 72 >>
stream
BT
/F1 14 Tf
50 720 Td
(Infosys FY2024 Financial Overview: Total revenue reached 153670 crore INR.) Tj
ET
endstream
endobj
5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000249 00000 n 
0000000371 00000 n 
trailer
<< /Size 6 /Root 1 0 R >>
startxref
454
%%EOF"""
    results["upload_valid_text"] = test_upload("infosys_annual_snippet.pdf", valid_text_pdf, expected_status=200)

    # 14. RAG Dedicated Query Endpoint
    results["rag_query"] = test_endpoint(
        "14. RAG Dedicated Query (/research/query)", "POST", "/research/query",
        {"query": "What was Infosys revenue according to the documents?"}
    )

    print("\n" + "="*60)
    print("FINAL SUMMARY REPORT:")
    passed_count = sum(1 for v in results.values() if v.get("success"))
    total_count = len(results)
    for k, v in results.items():
        tag = "[PASS]" if v.get("success") else "[FAIL]"
        code = v.get("status", "ERR")
        print(f"  {tag} {k:24} (HTTP {code})")
    print("="*60)
    print(f"RESULT: {passed_count}/{total_count} tests passed.")

if __name__ == "__main__":
    run_suite()
