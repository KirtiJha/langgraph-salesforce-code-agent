def generate_test_query(lwc_code: str) -> str:
    """Synchronous version of test query generation"""
    test_query = ""
    code_lower = lwc_code.lower()

    if "@wire" in code_lower:
        test_query += "wire decorator apex method testing "
    if "handleclick" in code_lower or "onclick" in code_lower:
        test_query += "event handler testing "
    if "modal" in code_lower:
        test_query += "modal component testing "
    if "form" in code_lower:
        test_query += "form testing validation "
    if "table" in code_lower:
        test_query += "datatable testing "

    return test_query if test_query else "basic lwc component testing patterns"
