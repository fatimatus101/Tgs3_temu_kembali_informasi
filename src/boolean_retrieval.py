"""Boolean Retrieval sederhana di atas inverted index (AND, OR, NOT; evaluasi kiri ke kanan)."""
from preprocessing import preprocess_text


class BooleanRetriever:
    def __init__(self, index):
        self.index = index
        self.all_docs = set(index.doc_len)

    def _docs_for(self, word):
        terms = preprocess_text(word)
        if not terms:
            return set()
        result = set(self.index.postings.get(terms[0], {}))
        for t in terms[1:]:
            result &= set(self.index.postings.get(t, {}))
        return result

    def search(self, query):
        """Contoh: 'telkomsel AND 5g', 'malware OR spyware', 'ai AND NOT telkomsel'.
        Dua kata tanpa operator dianggap AND."""
        result, op, negate = None, "AND", False
        for token in query.split():
            if token in ("AND", "OR"):
                op = token
            elif token == "NOT":
                negate = True
            else:
                docs = self._docs_for(token)
                if negate:
                    docs, negate = self.all_docs - docs, False
                if result is None:
                    result = docs
                elif op == "AND":
                    result = result & docs
                else:
                    result = result | docs
                op = "AND"
        return sorted(result or [], key=lambda d: int(d[1:]))
