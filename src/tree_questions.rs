//! Canonical Kaldi question sets for each context key and pdf class.
use crate::mono::{Output, Topology};
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use std::collections::BTreeSet;

pub(crate) fn topology_classes(data: &[u8]) -> PyResult<std::collections::BTreeMap<i32, i32>> {
    if let Some(binary) = data.strip_prefix(b"\0B") {
        let topology = crate::train_graph_model::Topology::read_topology(
            &mut crate::gmm::BinaryModel(binary),
        )?;
        let mut classes = std::collections::BTreeMap::new();
        for (p, &entry) in topology.phone_entry.iter().enumerate() {
            if entry >= 0 {
                let n = topology
                    .entry(p)?
                    .iter()
                    .map(|s| s.forward.max(s.looping))
                    .max()
                    .unwrap_or(-1)
                    + 1;
                classes.insert(p as i32, n);
            }
        }
        Ok(classes)
    } else {
        Ok(Topology::read(std::str::from_utf8(data).map_err(invalid)?)?.classes_per_phone())
    }
}

#[pyfunction]
pub(crate) fn compile_questions<'py>(
    py: Python<'py>,
    topology: &[u8],
    mut questions: Vec<Vec<i32>>,
    width: i32,
    central: i32,
    refine: i32,
    binary: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if width <= 0 || !(0..width).contains(&central) || refine < 0 {
        return Err(invalid(
            "invalid context or number of refinement iterations",
        ));
    }
    let classes = topology_classes(topology)?;
    let mut seen = BTreeSet::new();
    for q in &mut questions {
        q.sort_unstable();
        if q.windows(2).any(|p| p[0] == p[1]) {
            return Err(invalid("duplicate phone within a question"));
        }
        seen.extend(q.iter().copied());
    }
    if seen.iter().any(|p| !classes.contains_key(p)) {
        return Err(invalid("phone in questions missing from topology"));
    }
    questions.sort();
    questions.dedup();
    let count = *classes
        .values()
        .max()
        .ok_or_else(|| invalid("empty topology"))?;
    let pdf: Vec<Vec<i32>> = (1..count).map(|i| (0..i).collect()).collect();
    let mut out = Output::new(binary);
    out.token("<Questions>");
    for key in -1..width {
        out.token("<Key>");
        out.int(key);
        out.token("<QuestionsForKey>");
        let q = if key == -1 { &pdf } else { &questions };
        out.int(q.len() as i32);
        for v in q {
            out.integer_vector(v);
        }
        out.token("<RefineClustersOptions>");
        out.int(refine);
        out.int(2);
        out.token("</RefineClustersOptions>");
        out.token("</QuestionsForKey>");
    }
    out.token("</Questions>");
    Ok(PyBytes::new(py, &out.bytes))
}

pub(crate) struct KeyQuestions {
    pub questions: Vec<Vec<i32>>,
    pub refine: usize,
}

pub(crate) fn read_questions(
    data: &[u8],
) -> PyResult<std::collections::BTreeMap<i32, KeyQuestions>> {
    if !data.starts_with(b"\0B") {
        return read_text_questions(std::str::from_utf8(data).map_err(invalid)?);
    }
    let mut r = crate::gmm::BinaryModel(data);
    r.expect(b"\0B<Questions> ")?;
    let mut all = std::collections::BTreeMap::new();
    while r.0.starts_with(b"<Key> ") {
        r.expect(b"<Key> ")?;
        let key = r.integer()?;
        r.expect(b"<QuestionsForKey> ")?;
        let mut questions = Vec::new();
        for _ in 0..r.size()? {
            let size = r
                .size()?
                .checked_mul(4)
                .ok_or_else(|| invalid("question size overflow"))?;
            let question: Vec<i32> = r
                .take(size)?
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            if question.iter().any(|&v| v < 0) || question.windows(2).any(|v| v[0] >= v[1]) {
                return Err(invalid("unsorted or negative question values"));
            }
            questions.push(question);
        }
        r.expect(b"<RefineClustersOptions> ")?;
        let refine = r.size()?;
        let top_n = r.size()?;
        if top_n < 2 {
            return Err(invalid("invalid top-n for question refinement"));
        }
        r.expect(b"</RefineClustersOptions> </QuestionsForKey> ")?;
        if all
            .insert(key, KeyQuestions { questions, refine })
            .is_some()
        {
            return Err(invalid("duplicate question key"));
        }
    }
    r.expect(b"</Questions> ")?;
    Ok(all)
}

fn read_text_questions(text: &str) -> PyResult<std::collections::BTreeMap<i32, KeyQuestions>> {
    let mut tokens = text.split_whitespace();
    fn expect(tokens: &mut std::str::SplitWhitespace<'_>, tag: &str) -> PyResult<()> {
        if tokens.next() == Some(tag) {
            Ok(())
        } else {
            Err(invalid(format!("expected {tag} in questions")))
        }
    }
    fn int(tokens: &mut std::str::SplitWhitespace<'_>) -> PyResult<i32> {
        tokens
            .next()
            .ok_or_else(|| invalid("truncated questions"))?
            .parse()
            .map_err(invalid)
    }
    expect(&mut tokens, "<Questions>")?;
    let mut all = std::collections::BTreeMap::new();
    loop {
        match tokens.next() {
            Some("</Questions>") => return Ok(all),
            Some("<Key>") => (),
            _ => return Err(invalid("expected question key")),
        }
        let key = int(&mut tokens)?;
        expect(&mut tokens, "<QuestionsForKey>")?;
        let n = usize::try_from(int(&mut tokens)?).map_err(invalid)?;
        let mut questions = Vec::new();
        for _ in 0..n {
            expect(&mut tokens, "[")?;
            let mut q = Vec::new();
            loop {
                let word = tokens
                    .next()
                    .ok_or_else(|| invalid("truncated phone set"))?;
                if word == "]" {
                    break;
                }
                q.push(word.parse::<i32>().map_err(invalid)?);
            }
            if q.iter().any(|&x| x < 0) || q.windows(2).any(|v| v[0] >= v[1]) {
                return Err(invalid("unsorted or negative question values"));
            }
            questions.push(q);
        }
        expect(&mut tokens, "<RefineClustersOptions>")?;
        let refine = usize::try_from(int(&mut tokens)?).map_err(invalid)?;
        if int(&mut tokens)? < 2 {
            return Err(invalid("invalid refinement top-n"));
        }
        expect(&mut tokens, "</RefineClustersOptions>")?;
        expect(&mut tokens, "</QuestionsForKey>")?;
        if all
            .insert(key, KeyQuestions { questions, refine })
            .is_some()
        {
            return Err(invalid("duplicate question key"));
        }
    }
}
