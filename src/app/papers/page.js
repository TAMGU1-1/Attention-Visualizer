export const metadata = {
  title: "참고 논문 · Transformer Visualizer",
};

// usedFor ties each reference to the part of the site it explains, so a reader
// knows which paper to open for which screen.
const SECTIONS = [
  {
    // title: "기초",
    papers: [
      {
        title: "Attention Is All You Need",
        authors: "Vaswani et al.",
        venue: "NeurIPS 2017",
        url: "https://arxiv.org/abs/1706.03762",
        usedFor:
          "Self-Attention 수식 Softmax(QKᵀ/√d)V와 multi-head 구조. '계산 과정 보기'의 단계가 이 식을 그대로 따릅니다.",
      },
      {
        title:
          "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        authors: "Devlin et al.",
        venue: "NAACL 2019",
        url: "https://arxiv.org/abs/1810.04805",
        usedFor:
          "사이트가 계산하는 모델 구조 — 인코더, WordPiece 토큰, [CLS]/[SEP], [MASK] 빈칸 채우기.",
      },
      {
        title:
          "Well-Read Students Learn Better: On the Importance of Pre-training Compact Models",
        authors: "Turc et al.",
        venue: "arXiv 2019",
        url: "https://arxiv.org/abs/1908.08962",
        usedFor:
          "사이트에서 쓰는 bert-tiny(2층 · 128차원 · 2헤드) 체크포인트의 출처.",
      },
      {
        title: "What Does BERT Look At? An Analysis of BERT's Attention",
        authors: "Clark et al.",
        venue: "BlackboxNLP 2019",
        url: "https://arxiv.org/abs/1906.04341",
        usedFor:
          "head마다 주목하는 대상이 다르다는 분석. Layer와 Head를 바꿔 가며 보는 이유입니다.",
      },
      {
        title: "A Mathematical Framework for Transformer Circuits",
        authors: "Elhage et al.",
        venue: "Transformer Circuits Thread 2021",
        url: "https://transformer-circuits.pub/2021/framework/index.html",
        usedFor:
          "QK circuit · OV circuit 관점. ② Q·K·V 판독이 이 방식으로 만들어졌습니다.",
      },
    ],
  },
  
];

export default function PapersPage() {
  return (
    <main className="flex-1 bg-gray-100 p-6 md:p-10">
      <div className="mx-auto max-w-6xl rounded-xl bg-white p-6 text-gray-900 shadow-lg md:p-8">
        <h1 className="mb-3 text-3xl font-bold">참고 논문</h1>

        <p className="mb-8 text-gray-600">
          공부하고 이 사이트를 만들며 참고한 자료입니다. 
        </p>

        <div className="space-y-10">
          {SECTIONS.map((section) => (
            // <section key={section.title}>
            //   <h2 className="mb-4 text-xl font-semibold">{section.title}</h2>

              <ol className="space-y-4">
                {section.papers.map((paper) => (
                  <li
                    key={paper.url}
                    className="rounded-lg border border-gray-200 p-4"
                  >
                    <a
                      href={paper.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="font-semibold text-blue-700 underline-offset-2 hover:underline"
                    >
                      {paper.title}
                    </a>

                    <p className="mt-1 text-sm text-gray-500">
                      {paper.authors} · {paper.venue}
                    </p>

                    <p className="mt-2 text-sm text-gray-700">{paper.usedFor}</p>
                  </li>
                ))}
              </ol>
            // </section>
          ))}
        </div>
      </div>
    </main>
  );
}
