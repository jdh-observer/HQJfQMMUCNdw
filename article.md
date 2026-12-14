---
jupyter:
  jupytext:
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.8
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

```python
#!pip install -r ohtm_pipeline/requirements.txt
#!pip install -r requirements.txt
!pip install -e ohtm_pipeline
import plotly.io as pio
pio.renderers.default = "notebook_connected"
```

```python editable=true slideshow={"slide_type": ""}
from ohtm_pipeline.ohtm_pipeline.basic_functions.save_load import load_json_function
import matplotlib.pyplot as plt
import plotly.express as px
import pandas as pd
import pickle
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["title"] -->
# Topic Modeling “Beheimatung” – With An Oral History Topic Modeling Pipeline (OHTM)

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["contributor"] -->
### Philipp Bayerschmidt [![orcid](https://orcid.org/sites/default/files/images/orcid_16x16.png)](https://orcid.org/0009-0002-2743-2455) 
Institute for History and Biography (IGB), FernUniversität in Hagen, Germany
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["copyright"] -->
[![cc-by](https://licensebuttons.net/l/by/4.0/88x31.png)](https://creativecommons.org/licenses/by/4.0/) 
©Philipp Bayerschmidt. Published by De Gruyter in cooperation with the University of Luxembourg Centre for Contemporary and Digital History. This is an Open Access article distributed under the terms of the [Creative Commons Attribution License CC-BY](https://creativecommons.org/licenses/by/4.0/)
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["abstract"] -->
Digital platforms such as Oral-History.Digital have made thousands of life history interviews available for secondary analysis, yet collections of this size can hardly be analyzed manually. This article introduces the Oral History Topic Modeling Pipeline (OHTM-Pipeline), which applies Latent Dirichlet Allocation (LDA) to interview transcripts from different archives and in different file formats. At its core is the OHTM file, a data structure that keeps each sentence linked to its interview, speaker, and timecode, stores raw and cleaned text side by side, and documents all settings, stopwords, and results. The file thus allows research data and results to be made available for reuse. To comply with data protection regulations and the archives' terms of use, it can also be published in a pseudonymized version that omits transcripts and speakers and refers only to interview IDs. Via the timecodes, interview passages can still be traced back to the original recordings, provided that access to the respective archives is granted. Building on existing work on the computational analysis of oral history and testimony interviews, the pipeline extends these approaches to cross-collection, German-language corpora. As a proof of concept, it is applied to 991 German-language interviews from seven archives and 34 collections in order to identify narratives of “Heimat” and “Beheimatung” (home-making). Selected examples illustrate both the potential and the limitations of the method. Since the topic-document distribution does not guarantee that a document actually addresses the theme interpreted from a topic, the method must be understood as part of a qualitative research process, which the author's dissertation develops further in combination with grounded theory.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
## Modeling Oral History
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"9yxuw": [{"id": "20217732/LJKQKBSD", "source": "zotero"}], "bd9iu": [{"id": "20217732/SHS3GQ2V", "source": "zotero"}], "kjngx": [{"id": "20217732/SHS3GQ2V", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Ongoing digitization has transformed oral history and confronted it with new challenges, more recently in the German-speaking world as well. In much previous research, interviews were conducted by the researchers themselves and analyzed according to their specific research interests. They were often unavailable for secondary analysis, as they were scattered across numerous institutions and difficult to locate. Moreover, even in larger oral history archives, interviews could long be consulted only on site (<cite id="kjngx"><a href="#zotero%7C20217732%2FSHS3GQ2V">(Pagenstecher 2024)</a></cite>, p. 1, 3). Since 2020, the infrastructure project “Oral-History.Digital” (OHD), funded by the German Research Foundation (DFG), has been developing an interview portal in collaboration with five partner institutions. It is intended to serve oral history archives as a shared infrastructure for cataloging their interview collections and to provide researchers with a research environment (<cite id="bd9iu"><a href="#zotero%7C20217732%2FSHS3GQ2V">(Pagenstecher 2024)</a></cite>, p. 4–6). OHD has been online since September 2023 and currently allows researchers to search the holdings of 7,023 interviews from 57 archives (<cite id="9yxuw"><a href="#zotero%7C20217732%2FLJKQKBSD">(Oral-History.Digital n.d.)</a></cite>). Already during the project, the question arose of how such a large number of interviews could be handled in research and what a cross-collection analysis might look like.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"7rwdw": [{"id": "20217732/EKKVRCCE", "source": "zotero"}], "86bhi": [{"id": "20217732/GYVTICFJ", "source": "zotero"}], "bh4vu": [{"id": "20217732/GP9Q4XV3", "source": "zotero"}], "c9mrl": [{"id": "20217732/SMT6TLS8", "source": "zotero"}], "co1of": [{"id": "20217732/SMT6TLS8", "source": "zotero"}], "f7xel": [{"id": "20217732/CQ6D4YB5", "source": "zotero"}], "mdj4g": [{"id": "20217732/2J6TXA2M", "source": "zotero"}], "xhfc8": [{"id": "20217732/72D4T9FI", "source": "zotero"}], "xlnvo": [{"id": "20217732/JP3U4DS5", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Analyzing such a large number of interviews manually would require considerable effort and would hardly be feasible within a single research project. Computational methods offer a way to identify thematic patterns across collections. The potential of digital methods for oral history has already been discussed with regard to infrastructure, access, and the reuse of interviews as research data
(<cite id="86bhi"><a href="#zotero%7C20217732%2FGYVTICFJ">(Pagenstecher 2017)</a></cite>, <cite id="xhfc8"><a href="#zotero%7C20217732%2F72D4T9FI">(Leh 2023)</a></cite>, <cite id="bh4vu"><a href="#zotero%7C20217732%2FGP9Q4XV3">(Boyd and Larson 2014)</a></cite>). Text mining techniques such as word frequencies and n-grams have also been applied to archived interviews (<cite id="7rwdw"><a href="#zotero%7C20217732%2FEKKVRCCE">(Gerstenberg and Pagenstecher 2022)</a></cite>, p. 163f.; <cite id="c9mrl"><a href="#zotero%7C20217732%2FSMT6TLS8">(Möbus 2020)</a></cite>; <cite id="mdj4g"><a href="#zotero%7C20217732%2F2J6TXA2M">(Brown and Shackel 2023)</a></cite>). Topic modeling in particular has already been tested on life history interviews (<cite id="co1of"><a href="#zotero%7C20217732%2FSMT6TLS8">(Möbus 2020)</a></cite>; <cite id="f7xel"><a href="#zotero%7C20217732%2FCQ6D4YB5">(Hodel, Möbus, and Serif 2022)</a></cite>; <cite id="xlnvo"><a href="#zotero%7C20217732%2FJP3U4DS5">(Ifergan et al. 2024)</a></cite>). These studies demonstrate the potential of topic modeling for the analysis of life history interviews, but they mostly rely on single or thematically similar collections. For interviews from several thematically diverse archives with different file formats and transcription conventions, a reusable workflow that keeps the results traceable down to the individual interview passage is still lacking. This is where the Oral History Topic Modeling Pipeline (OHTM-Pipeline) comes in.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"46dc8": [{"id": "20217732/NGJ3HCW2", "source": "zotero"}], "gwo87": [{"id": "20217732/FEDZL2LS", "source": "zotero"}], "l4343": [{"id": "20217732/CXQ3VQDY", "source": "zotero"}], "ld5uf": [{"id": "20217732/UYJSBVJV", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Although Python packages for Latent Dirichlet Allocation (LDA) (<cite id="46dc8"><a href="#zotero%7C20217732%2FNGJ3HCW2">(Blei, Ng, and Jordan 2003)</a></cite>) such as Gensim (<cite id="l4343"><a href="#zotero%7C20217732%2FCXQ3VQDY">(Řehůřek, n.d.)</a></cite>; <cite id="ld5uf"><a href="#zotero%7C20217732%2FUYJSBVJV">(Řehůřek and Sojka 2010)</a></cite>) or the MALLET wrapper (<cite id="gwo87"><a href="#zotero%7C20217732%2FFEDZL2LS">(McCallum 2002)</a></cite>) exist, they process plain text and do not retain speaker labels, timecodes, or the link between raw and preprocessed text. The interviews are processed at the level of the transcript, so that, depending on the transcription conventions, some elements of the oral source are lost, such as dialect, pauses, or intonation. Moreover, existing topic modeling packages treat text as a bag of words, so that speaker labels would merely be one word among many within a passage, and their attribution would be lost. Information such as speaker labels and timecodes must therefore remain linked to the data, even though it does not enter the computation. This makes it possible, for instance, to determine the interviewers' share of the corpus and to trace every result back to its position in the recording.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"ofj0k": [{"id": "20217732/5TSGYEK2", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
To ensure the greatest possible transparency and reproducibility, all data, settings, and results are stored in a single central file, the OHTM file. Depending on the archives' terms of use, this file can be published. Where the interviews themselves cannot be published, it can be released in a reduced form without transcripts; via the interview IDs, which serve as pseudonyms, and the timecodes, the results remain traceable to the interviews, which are accessible via OHD in accordance with the archives' terms of use. This addresses one of the central promises of the digital humanities: the reusability of research data (<cite id="ofj0k"><a href="#zotero%7C20217732%2F5TSGYEK2">(Wilkinson et al. 2016)</a></cite>).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"4wknc": [{"id": "20217732/XDEZMGN2", "source": "zotero"}], "ery1c": [{"id": "20217732/PWDTM7BC", "source": "zotero"}], "w4snq": [{"id": "20217732/9AQGA6VS", "source": "zotero"}], "z691c": [{"id": "20217732/2J6TXA2M", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
This research falls within the fields of digital history and oral history. Digital history deals with the analysis of historical source corpora using digital methods (<cite id="ery1c"><a href="#zotero%7C20217732%2FPWDTM7BC">(Hiltmann 2022)</a></cite>). The interviews used in this study come mostly from oral history projects and were conducted within various research projects. Many qualitative approaches proceed from the premise that the interview forms a unity and that individual passages are interpreted in the context of the whole life story (<cite id="w4snq"><a href="#zotero%7C20217732%2F9AQGA6VS">(Rosenthal 1995)</a></cite>). A quantitative approach such as topic modeling seems to contradict this premise at first glance. The pipeline presented here does not resolve this tension, as the unit of analysis is a passage rather than the whole life story. It mitigates it by enabling a scalable reading approach (<cite id="4wknc"><a href="#zotero%7C20217732%2FXDEZMGN2">(Krautter 2024)</a></cite>): each passage remains linked to its position in the interview, so that its context can be consulted where needed, and the topic weights are not treated as a statistical result in their own right but as an entry point for close reading. The approach is not meant to replace established methods of analysis but to complement them (<cite id="z691c"><a href="#zotero%7C20217732%2F2J6TXA2M">(Brown and Shackel 2023)</a></cite>, p. 2).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0y89o": [{"id": "20217732/FIHCUQL9", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
This article is part of a cumulative doctoral project that combines topic modeling with grounded theory in order to qualitatively analyze a cross-collection corpus of life history interviews on *Heimat* (home, homeland) and *Beheimatung* (home-making, the process of coming to feel at home). The doctoral project is based at the Digital Humanities Center of the University of Bern and originated within the project Oral-History.Digital, funded by the German Research Foundation (DFG), at the Institute for History and Biography of the FernUniversität in Hagen. The article focuses on the structure and functionality of the OHTM-Pipeline. The pipeline is designed to open up the content of a cross-collection corpus so that it can subsequently be analyzed with regard to a specific research topic. It is thus not tied to a particular subject but is intended for content-related work with oral history interviews in general. Its applicability is demonstrated in a proof of concept on *Heimat* and *Beheimatung*, showing how the pipeline can be used to retrieve thematically relevant interview passages across collections and to trace them back to the individual interview. The research corpus comprises 991 interviews from seven archives and a total of 34 collections. In addition, the article examines how many of the suggested passages proved relevant in close reading and how the approach compares to a keyword search. A content analysis of the retrieved passages with regard to *Heimat* and *Beheimatung* is not the subject of this article; it is carried out in the dissertation (for first results, see <cite id="0y89o"><a href="#zotero%7C20217732%2FFIHCUQL9">(Bayerschmidt 2026)</a></cite>).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->

After a brief introduction to the concepts of *Heimat* and *Beheimatung*, an overview of topic modeling and of computational approaches to oral history, and a description of the corpus, the article follows the structure of the pipeline. It starts with the data structure, the OHTM file, followed by preprocessing, parameter setting, and the evaluation of the topic model. After selecting the topics relevant to the research question, the results are presented. The conclusion discusses the possibilities and limitations of the approach.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["anchor-sec-heimat"] -->
## What Is Heimat and How to Make It
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0lz79": [{"id": "20217732/6KAVA5YG", "source": "zotero"}], "5jjbh": [{"id": "20217732/CBXIFRVG", "source": "zotero"}], "94dfa": [{"id": "20217732/L7LCZ2SY", "source": "zotero"}], "h343s": [{"id": "20217732/6HBPL7EY", "source": "zotero"}], "ilpdu": [{"id": "20217732/ZDNGPUF3", "source": "zotero"}], "n59fb": [{"id": "20217732/MYVQS8JW", "source": "zotero"}], "o39ic": [{"id": "20217732/6HBPL7EY", "source": "zotero"}], "tbu4y": [{"id": "20217732/R3FP85YZ", "source": "zotero"}], "vpe7r": [{"id": "20217732/CBXIFRVG", "source": "zotero"}], "z9g39": [{"id": "20217732/6HBPL7EY", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
*Heimat* (home) has long been a much-discussed topic in Germany. Not only its historical burden but also more recent events, such as reunification and particularly the debate on migration since 2015, have made it a highly topical issue that continues to shape social and political debates. The various emphases, approaches, and interpretations of *Heimat* make it virtually impossible to formulate a precise definition (<cite id="tbu4y"><a href="#zotero%7C20217732%2FR3FP85YZ">(Kück 2021)</a></cite>; <cite id="ilpdu"><a href="#zotero%7C20217732%2FZDNGPUF3">(Scharnowski 2019)</a></cite>; <cite id="94dfa"><a href="#zotero%7C20217732%2FL7LCZ2SY">(Oesterhelt 2022)</a></cite>). In a traditional understanding, *Heimat* is often conceived as an attachment to a concrete place: a place of origin, a place of residence, a region, or a country. These are real places that can be left and revisited (<cite id="0lz79"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 183; <cite id="h343s"><a href="#zotero%7C20217732%2F6HBPL7EY">(Demantowsky 2021)</a></cite>, p. 177). This understanding conveys belonging while at the same time excluding all those who are not part of this *Heimat* (<cite id="n59fb"><a href="#zotero%7C20217732%2FMYVQS8JW">(Korfkamp and Steuten 2022)</a></cite>, p. 94f., 140; <cite id="5jjbh"><a href="#zotero%7C20217732%2FCBXIFRVG">(Binder 2008)</a></cite>, p. 11; <cite id="z9g39"><a href="#zotero%7C20217732%2F6HBPL7EY">(Demantowsky 2021)</a></cite>, p. 183). *Heimat* can, however, also be understood as an imagined place that is not given but must first be created or restored (<cite id="vpe7r"><a href="#zotero%7C20217732%2FCBXIFRVG">(Binder 2008)</a></cite>, p. 10; <cite id="o39ic"><a href="#zotero%7C20217732%2F6HBPL7EY">(Demantowsky 2021)</a></cite>, p. 178).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"nh1aw": [{"id": "20217732/CBXIFRVG", "source": "zotero"}], "vwja5": [{"id": "20217732/6HBPL7EY", "source": "zotero"}], "w91jv": [{"id": "20217732/CBXIFRVG", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
In the context of migration, this place-based understanding reaches its limits, as people live with several *Heimaten* or experience a loss of *Heimat* altogether <cite id="nh1aw"><a href="#zotero%7C20217732%2FCBXIFRVG">(Binder 2008)</a></cite>. Since the 1970s, and increasingly in recent years, numerous studies have therefore argued for detaching the concept of *Heimat* from rigid spatial references and from its historical burden. Instead, subjective, emotional, and spatio-temporal dimensions have come to the fore (<cite id="w91jv"><a href="#zotero%7C20217732%2FCBXIFRVG">(Binder 2008)</a></cite>; <cite id="vwja5"><a href="#zotero%7C20217732%2F6HBPL7EY">(Demantowsky 2021)</a></cite>).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"lv4ge": [{"id": "20217732/3ELLUTS7", "source": "zotero"}], "upag4": [{"id": "20217732/6KAVA5YG", "source": "zotero"}], "ztcn7": [{"id": "20217732/6KAVA5YG", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Mitzscherlich adopts a subject-centered approach that focuses on processes of *Beheimatung*. She emphasizes the individual's ongoing engagement with a (social) space that is regarded as *Heimat* or is only made into one. These processes need not be completed and can extend over a lifetime (<cite id="upag4"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 185, 188; <cite id="lv4ge"><a href="#zotero%7C20217732%2F3ELLUTS7">(Mitzscherlich 1997)</a></cite>). It is this processual character, *Beheimatung*, that forms the starting point for the question of how people narrate it in interviews. According to Mitzscherlich, *Beheimatung* is closely linked to a positive feeling of *Heimat* that develops over time and comprises three dimensions. Firstly, the "sense of control" describes the experience of being able to move confidently and act effectively in one's own environment. This includes practical steps that establish existential security, such as finding housing, a job, or obtaining a residence permit, but also furnishing an apartment and learning routes and routines. Their success depends heavily on resources such as education or language skills. Secondly, the "sense of community" refers to the experience of social belonging, of being known and recognized, and is reflected, for example, in migrants settling where emotional exchange and community with people of the same origin are possible. Thirdly, the "sense of coherence" concerns whether one's own life can be interpreted as meaningful, even when it is marked by ruptures. Shared values and beliefs play a role here, and religion in particular can be experienced as an "inner" *Heimat* and a source of emotional support in an unfamiliar environment (<cite id="ztcn7"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 187–189).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"8dmp3": [{"id": "20217732/6QS5ZLRL", "source": "zotero"}], "nq8op": [{"id": "20217732/6HBPL7EY", "source": "zotero"}], "w1in6": [{"id": "20217732/CBXIFRVG", "source": "zotero"}], "yt4xl": [{"id": "20217732/6KAVA5YG", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
In this vein, numerous studies propose moving away from a fixed definition of *Heimat* and instead examining how people appropriate a place, arrive, and come to belong (<cite id="8dmp3"><a href="#zotero%7C20217732%2F6QS5ZLRL">(Jäger 2018)</a></cite>, p. 26; <cite id="w1in6"><a href="#zotero%7C20217732%2FCBXIFRVG">(Binder 2008)</a></cite>, p. 12; <cite id="nq8op"><a href="#zotero%7C20217732%2F6HBPL7EY">(Demantowsky 2021)</a></cite>, p. 187; <cite id="yt4xl"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 188f.). In what follows, narratives of *Beheimatung* are understood as narratives in which people address processes of arriving and locating themselves. These also include the outcomes of such processes, such as a feeling of having arrived. The study is based on life history interviews. If *Heimat* is understood as individual, linked to one's own identity, and processual, sources are needed that make developments visible over longer periods of time. Life history interviews provide this. Ideally, narrators recount their entire lives, contextualize various actions and experiences, and show how they have positioned themselves in places and social contexts. The article takes an open approach: rather than adopting a fixed definition of *Heimat*, it uses narratives of *Beheimatung* to examine how *Heimat* and *Beheimatung* are interpreted and produced in the interviews themselves, whether explicitly or implicitly.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0ji6h": [{"id": "20217732/A7RFH9BZ", "source": "zotero"}], "28abj": [{"id": "20217732/R3FP85YZ", "source": "zotero"}], "80ius": [{"id": "20217732/UBAJF6WP", "source": "zotero"}], "ld7km": [{"id": "20217732/UBAJF6WP", "source": "zotero"}], "t1yl9": [{"id": "20217732/P7TX8MW9", "source": "zotero"}], "xxael": [{"id": "20217732/DE2YXMYR", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Several qualitative interview studies on *Heimat* and *Beheimatung* among migrants in Germany already exist (<cite id="80ius"><a href="#zotero%7C20217732%2FUBAJF6WP">(Lehmann 1991)</a></cite>; <cite id="0ji6h"><a href="#zotero%7C20217732%2FA7RFH9BZ">(Rieker 2003)</a></cite>; <cite id="xxael"><a href="#zotero%7C20217732%2FDE2YXMYR">(Aysel 2018)</a></cite>; <cite id="t1yl9"><a href="#zotero%7C20217732%2FP7TX8MW9">(Köchling-Farahwaran 2018)</a></cite>; <cite id="28abj"><a href="#zotero%7C20217732%2FR3FP85YZ">(Kück 2021)</a></cite>). Most of them are based on interviews conducted specifically for the respective study, with samples of eight to just over 30 people, a size typical of oral history research; Lehmann's study, with well over 200 interviews, is the exception <cite id="ld7km"><a href="#zotero%7C20217732%2FUBAJF6WP">(Lehmann 1991)</a></cite>. Each study focuses on a particular group, such as expellees, Italian "guest workers", Turkish families, or refugees. By contrast, the reuse of existing interviews from different collections makes it possible to compare narratives of *Beheimatung* across groups and migration contexts.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"jox4u": [{"id": "20217732/6KAVA5YG", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->

However, in order to identify and examine narratives of *Heimat*, it is first necessary to reduce them to a linguistic level. The manner and vocabulary employed in the discourse surrounding the concept of *Heimat* are a subject that merits investigation. A simple keyword search is of limited use in this context, since *Heimat* cannot be reduced to a set of clearly definable terms but resonates with a wide range of related concepts. Following Mitzscherlich, processes of *Beheimatung* can be expected to surface in accounts of everyday experiences such as housing, work, residence status, language, family, community, and religion, which relate to the dimensions of control, community, and coherence (<cite id="jox4u"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 188f.). The term *Heimat* itself may be absent from such narratives or used in other senses, as in *Heimatstadt* (hometown) or *Heimatverein* (local heritage association). Furthermore, the question arises as to whether the term *Heimat* is used explicitly or is instead implied within various narratives. Therefore, the individual passages of the corpus must be analyzed on the basis of the words used in them in order to determine whether and how they refer to *Heimat* and *Beheimatung*. Given the length and number of the interviews, analyzing all of them manually is hardly feasible. Consequently, alternative approaches had to be identified. Distant reading methods such as topic modeling are promising in this respect, as they identify thematic clusters of co-occurring words across the approximately 1,000 interviews without requiring predefined search terms.

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
Topics that capture these everyday processes of *Beheimatung* can serve as entry points to narratives of *Beheimatung*, even where the term *Heimat* itself is not mentioned. The extent to which the relevant passages do without the term *Heimat* is examined in the excursus (see [Excursus](#anchor-chap-excursus)).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["anchor-chap-corpus"] -->
## Where to Find Heimat: Presenting the Corpus
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
For this study, a research corpus of 991 interviews from seven archives and 34 individual collections was compiled: 681 interviews from 25 collections of the “Archiv ‘Deutsches Gedächtnis’. Forschungsdatenzentrum des Instituts für Geschichte und Biographie” (ADG); 180 interviews from two collections of the “Interview-Archiv ‘Zwangsarbeit 1939–1945’” (ZWA) and 23 interviews from the collection “Colonia Dignidad. Ein chilenisch-deutsches Oral History-Archiv” (CDG), both at Freie Universität Berlin; 38 interviews from three collections of the “Werkstatt der Erinnerung” (WdE) at the Forschungsstelle für Zeitgeschichte in Hamburg; 10 interviews from the “Zeitzeugenarchiv FVV” of the Dokumentationszentrum Flucht, Vertreibung, Versöhnung (FVV); 14 interviews from the collection “Erzählte Lebensgeschichten von Menschen mit Fluchterfahrung von 1945 bis heute” of the Museum Friedland (MFL); and 45 interviews from a collection of the “Hannah-Arendt-Institut für Totalitarismusforschung e.V.” on childhood and youth during and after the period of German reunification (HAI). The corpus is heterogeneous in terms of generations, social backgrounds, and topics. Migration was deliberately not a primary criterion in the selection.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
Within the available holdings, all collections were included in order to reflect the composition of a thematically mixed online portal in which a cross-collection secondary analysis, here on *Beheimatung*, was to be tested. Since topic modeling algorithms infer statistical relationships from the co-occurrence of words, a corpus that is as large as possible and typologically similar yet diverse in content helps to estimate word distributions reliably.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
To assess the accuracy of the results at a later stage, the interviews were categorized according to possible migration contexts on the basis of metadata and collection descriptions. Accordingly, 187 interviews in the corpus are associated with migration, either through their metadata (place of origin and place of residence) or through the collection description (see [Excursus](#anchor-chap-excursus)).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The research corpus was compiled over an extended period by requesting the interview transcripts from the archives, which then provided them. The selection therefore depended on which archives agreed and which transcripts were available in digital form. Consequently, the corpus is representative neither of society nor of oral history holdings as a whole. Only German-language interviews were included; the interviews from the Archiv Zwangsarbeit were available in German translation. Whether and to what extent the transcripts contain passages in other languages was not examined before the corpus was compiled. In parallel, ten interviews labeled as migration interviews in the metadata were read qualitatively in a preliminary study. The results served, first, to gain an initial impression of how people narrate *Beheimatung*. Second, selected passages from these interviews were later used as marker passages to check which topic weights a given model assigned to them. These marker passages did not enter the computation and served only as a point of orientation when evaluating models.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"42f5f": [{"id": "20217732/NTTCKAGE", "source": "zotero"}], "6hv5o": [{"id": "20217732/NTTCKAGE", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Working with transcripts is common practice in oral history, as the written form allows for various ways of handling the material: texts can be searched, skimmed, annotated, and divided into sections. Topic modeling, moreover, requires text as the basis for computing statistical word relationships. The corpus is therefore processed and examined in its written form, as transcripts. What information is lost in transcription compared to the recording depends largely on the respective transcription guidelines, for instance on whether and how facial expressions, gestures, pauses, or emotional reactions are transcribed. Every transcription is, to some extent, also an interpretation (<cite id="6hv5o"><a href="#zotero%7C20217732%2FNTTCKAGE">(Niethammer [1985] 2012)</a></cite>, p. 50–52). For the computation, annotations in brackets were not removed; only the brackets themselves were deleted, except for content in angle brackets (`<TEXT>`), which was removed entirely. Annotations were removed only if they had been added to the stopword list in the course of the research process because of their frequency. Rare annotations, by contrast, were retained and may enter the computation. For close reading, all information remains preserved in the transcripts; the modifications apply exclusively to the computation. The speaker labels are retained in the data and can be taken into account in the analysis, but they do not enter the computation. Although Niethammer emphasizes that the transcript is no substitute for the recording, to which researchers should repeatedly return (<cite id="42f5f"><a href="#zotero%7C20217732%2FNTTCKAGE">(Niethammer [1985] 2012)</a></cite>, p. 55f.), this study could meet that standard only in part. Via the timecodes, the OHTM-Dashboard provides access to the corresponding position in the recording, provided it is available in OHD, and this option was used during the exploratory search. The subsequent analysis, however, was based predominantly on the transcripts.
<!-- #endregion -->

The rights to the interviews lie with the respective archives, which set their own terms of use. These require that personality rights and the legitimate interests of third parties be protected and permit sharing with third parties only with separate authorization. Processing the transcripts with commercial language models on external servers was therefore not an option.

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
## Choosing the Route: Topic Modeling and Oral History
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### The LDA Route: Functioning, Alternatives and Limitations
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"2x1f9": [{"id": "20217732/NGJ3HCW2", "source": "zotero"}], "cqj96": [{"id": "20217732/NGJ3HCW2", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The topic modeling used in this study is based on the Latent Dirichlet Allocation (LDA) (<cite id="2x1f9"><a href="#zotero%7C20217732%2FNGJ3HCW2">(Blei, Ng, and Jordan 2003)</a></cite>) method, which calculates the statistical distribution and co-occurrence of the individual words that occur in a document to each other and assigns the words to topics. The resulting word lists of topics can then be interpreted thematically and traced back to the documents via the topic-document distribution. LDA operates under the assumption that each document represents a composition of different topics and consequently assigns a weighting to each topic (<cite id="cqj96"><a href="#zotero%7C20217732%2FNGJ3HCW2">(Blei, Ng, and Jordan 2003)</a></cite>).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"08wpz": [{"id": "20217732/NGJ3HCW2", "source": "zotero"}], "819us": [{"id": "20217732/FEDZL2LS", "source": "zotero"}], "886ei": [{"id": "20217732/BKIAIJ6N", "source": "zotero"}], "bbu06": [{"id": "20217732/UYJSBVJV", "source": "zotero"}], "ktlwd": [{"id": "20217732/FSLMX35I", "source": "zotero"}], "uz4zn": [{"id": "20217732/CQ6D4YB5", "source": "zotero"}], "w6tsc": [{"id": "20217732/NGJ3HCW2", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
LDA can be used with two different established approaches: MALLET (<cite id="819us"><a href="#zotero%7C20217732%2FFEDZL2LS">(McCallum 2002)</a></cite>), which runs on Java and is based on Gibbs sampling (<cite id="ktlwd"><a href="#zotero%7C20217732%2FFSLMX35I">(Griffiths and Steyvers 2004)</a></cite>), and Gensim (<cite id="bbu06"><a href="#zotero%7C20217732%2FUYJSBVJV">(Řehůřek and Sojka 2010)</a></cite>), which runs in Python and attempts a statistical approach based on online variational Bayes (<cite id="886ei"><a href="#zotero%7C20217732%2FBKIAIJ6N">(Hoffman, Bach, and Blei 2010)</a></cite>). A comparative study of various historical corpora has demonstrated that topic modeling with LDA MALLET achieves optimal outcomes for life history corpora (<cite id="uz4zn"><a href="#zotero%7C20217732%2FCQ6D4YB5">(Hodel, Möbus, and Serif 2022)</a></cite>). The effectiveness of topic modeling as a methodological approach is attributable to the fact that the statistical calculation of words is based solely on the corpus, without the need for external information. The composition of the documents is calculated exclusively on the words in the corpus using the bag-of-words approach. The order of the words in the documents and linguistic relationships are irrelevant; it is only a matter of the frequency with which a word occurs in combination with another word in the same unit (<cite id="w6tsc"><a href="#zotero%7C20217732%2FNGJ3HCW2">(Blei, Ng, and Jordan 2003)</a></cite>, p. 994f.). The statistical calculation and probability distribution of the words to the topics and of the topics across the documents is conducted in an iterative process, whereby results are corrected and rechecked by repeatedly analyzing the documents. Words are assigned to topics, and topics to documents, each with a certain probability. Therefore, word lists are obtained for the individual topics, which occur in the documents with decreasing probability. The most notable aspect of this approach is that the word lists, which were calculated exclusively based on statistical composition, frequently exhibit semantic correlations that can be interpreted thematically by researchers and traced back into the texts. This insight signifies that themes can be identified in text passages without the necessity of providing external information to the model (<cite id="08wpz"><a href="#zotero%7C20217732%2FNGJ3HCW2">(Blei, Ng, and Jordan 2003)</a></cite>, p. 995–999). However, topic modeling does not function according to a simple “plug and play” principle, as it requires presettings that must be carefully coordinated with each other, since they have a considerable influence on the results.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"eljkt": [{"id": "20217732/F8E46RVN", "source": "zotero"}], "mktld": [{"id": "20217732/5KWU92SD", "source": "zotero"}], "qcr8j": [{"id": "20217732/F8E46RVN", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
This presetting includes determining the number of topics, which represents a preliminary assumption as to how many different topics are contained in a corpus. The number of iterations is determined by the frequency with which the algorithm processes the corpus to calculate results and correct the distribution based on individual documents. However, it is important to note that this value also determines when a model is completed, as topic modeling does not have a fixed end point that is dependent on the quality of the results. Instead, it runs through the number of iterations specified for the calculation. The random seed sets the starting value of the random number generator, thereby establishing the initial random assignment of words to topics from which the calculation starts. A fixed or predefined random seed ensures that the calculation always initiates from the same point, with otherwise constant parameters. Consequently, this enables the investigation of the influence of other parameters with constant factors, and the reproduction of results by other researchers. In addition to these parameters, there are also so-called hyperparameters that have a direct influence on the algorithm and the probability calculation. Alpha influences the distribution of the probability of the topics across the documents, and beta the distribution of the probability of the words in the topics. The optimization interval (`optimize_interval`) determines how often, that is, after how many iterations, alpha is re-estimated on the basis of the previous calculations (<cite id="qcr8j"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>, p. 14f.). The preprocessing of the corpus exerts a considerable influence on the results, a matter that is addressed in greater detail in the relevant chapters of the pipeline. The present challenge is to ascertain the optimal settings for these parameters for the specific research corpus. Given their substantial impact on outcomes, the question arises as to when a model is deemed accurate or of high quality. Established methods and metrics exist to describe the quality of topic models by calculating and comparing these results (<cite id="eljkt"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>, p. 34–54). However, previous research has shown that these methods are not conducive to evaluating the quality of topic models (<cite id="mktld"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 28–36).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"3na7q": [{"id": "20217732/HGJPHBR2", "source": "zotero"}], "fksrm": [{"id": "20217732/YS9UZ9PJ", "source": "zotero"}], "gff1m": [{"id": "20217732/BLCW8FH6", "source": "zotero"}], "q896a": [{"id": "20217732/D3KBRXUR", "source": "zotero"}], "qtb4l": [{"id": "20217732/QR5LS2Y7", "source": "zotero"}], "slvy1": [{"id": "20217732/7G6V3JZC", "source": "zotero"}], "wo54a": [{"id": "20217732/TZBHMXAR", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
It is not possible to predict which parameter settings are useful for which composition of a corpus. The evaluation of the results of a topic model has long been the subject of extensive interdisciplinary debate (<cite id="qtb4l"><a href="#zotero%7C20217732%2FQR5LS2Y7">(Chang et al. 2009)</a></cite>; <cite id="gff1m"><a href="#zotero%7C20217732%2FBLCW8FH6">(Lau, Newman, and Baldwin 2014)</a></cite>; <cite id="wo54a"><a href="#zotero%7C20217732%2FTZBHMXAR">(Khodorchenko, Butakov, and Nasonov 2022)</a></cite>; <cite id="fksrm"><a href="#zotero%7C20217732%2FYS9UZ9PJ">(Miner et al. 2023)</a></cite>; <cite id="slvy1"><a href="#zotero%7C20217732%2F7G6V3JZC">(Shi et al. 2019)</a></cite>; <cite id="q896a"><a href="#zotero%7C20217732%2FD3KBRXUR">(Dobson 2020)</a></cite>). In a previous research project with Dennis Möbus, a qualitative approach was chosen to determine the parameters and, above all, the optimal number of topics. A range of models was calculated, incorporating both maximum and minimum values: one model incorporated 50 topics, another 500 topics. The topic word lists, individual text passages, and the topic-document distribution were then analyzed in a cursory manner to ascertain whether the number of topics was excessive or insufficient. The threshold values of the parameter under investigation are then approximated successively, with the results undergoing further analysis and correction until a suitable model is identified (<cite id="3na7q"><a href="#zotero%7C20217732%2FHGJPHBR2">(Bayerschmidt and Möbus 2025)</a></cite>). The selection of a suitable model depends on the specific research question or interest. This iterative approach to the final topic model signifies that the method does not start with the final model, but rather with the search for the ideal parameters. Topic modeling is not merely a methodological approach; rather, it constitutes an integral component of the analytical process itself.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"3l5ex": [{"id": "20217732/Q25E4MUY", "source": "zotero"}], "9d8qr": [{"id": "20217732/DSKH8Q69", "source": "zotero"}], "ej9dk": [{"id": "20217732/N9AAUZEZ", "source": "zotero"}], "ohktc": [{"id": "20217732/F8E46RVN", "source": "zotero"}], "postn": [{"id": "20217732/CQ6D4YB5", "source": "zotero"}], "t94ce": [{"id": "20217732/QQDW3Z4W", "source": "zotero"}], "uj9ug": [{"id": "20217732/PQR4BQMA", "source": "zotero"}], "uxflj": [{"id": "20217732/AP8GLR7B", "source": "zotero"}], "ywxlm": [{"id": "20217732/IF7BCK5V", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Topic modeling based on LDA is widely used in the digital humanities and forms part of many research projects (<cite id="ywxlm"><a href="#zotero%7C20217732%2FIF7BCK5V">(Althage 2022)</a></cite>; <cite id="ohktc"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>; <cite id="postn"><a href="#zotero%7C20217732%2FCQ6D4YB5">(Hodel, Möbus, and Serif 2022)</a></cite>; <cite id="9d8qr"><a href="#zotero%7C20217732%2FDSKH8Q69">(Giménez and Gillings 2026)</a></cite>). However, various technical alternatives have been available for some years (<cite id="uxflj"><a href="#zotero%7C20217732%2FAP8GLR7B">(Churchill and Singh 2022)</a></cite>). Driven by the development of embeddings and transformer-based language models, vector-based topic modeling approaches such as LDA2vec, Top2Vec, and BERTopic have also become established (<cite id="t94ce"><a href="#zotero%7C20217732%2FQQDW3Z4W">(Moody 2016)</a></cite>; <cite id="uj9ug"><a href="#zotero%7C20217732%2FPQR4BQMA">(Angelov 2020)</a></cite>; <cite id="3l5ex"><a href="#zotero%7C20217732%2FQ25E4MUY">(Grootendorst 2022)</a></cite>). Recent advances in large language models (LLMs) and their growing accessibility now also make it possible to generate topics directly with LLMs (<cite id="ej9dk"><a href="#zotero%7C20217732%2FN9AAUZEZ">(Pham et al. 2024)</a></cite>).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0085n": [{"id": "20217732/HGJPHBR2", "source": "zotero"}], "rvj4z": [{"id": "20217732/HGJPHBR2", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
BERTopic represents each document in a research corpus as a vector in a high-dimensional space, based on its words and their context. The distances between these vectors indicate thematic similarities or differences. The vectors are then clustered, with each cluster forming a topic and its associated words. In preliminary studies, BERTopic already produced convincing results with its default settings (<cite id="0085n"><a href="#zotero%7C20217732%2FHGJPHBR2">(Bayerschmidt and Möbus 2025)</a></cite>, p. 84–88). As a modular pipeline, however, it allows for numerous combinations of embedding model, dimensionality reduction, and clustering algorithm. These many combinations and the associated time investment raise the question of whether this effort is justified by the results compared to LDA (<cite id="rvj4z"><a href="#zotero%7C20217732%2FHGJPHBR2">(Bayerschmidt and Möbus 2025)</a></cite>, p. 87f.). By default, BERTopic assigns each document to only one cluster, and thus to one topic, whereas LDA assigns each document a weight for every topic. Although a topic distribution per document can be computed retrospectively in BERTopic by applying the clusters to the documents, this is only an approximation and not a core component of the method. As a result, the thematic mixture characteristic of life history narratives is largely neglected.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"gpcss": [{"id": "20217732/N9AAUZEZ", "source": "zotero"}], "hbcyt": [{"id": "20217732/6HQ8ZVGC", "source": "zotero"}], "n1b1u": [{"id": "20217732/N9AAUZEZ", "source": "zotero"}], "qx6bt": [{"id": "20217732/3HA5LPF7", "source": "zotero"}], "r0slq": [{"id": "20217732/3HA5LPF7", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The rapidly improving quality and accessibility of open-weight models do not render topic modeling obsolete. LLM-based approaches can, in some cases, produce topics that are easier for researchers to interpret, but they rely on powerful commercial models and several processing steps, which entails corresponding financial costs (<cite id="gpcss"><a href="#zotero%7C20217732%2FN9AAUZEZ">(Pham et al. 2024)</a></cite>, p. 2956, 2964). Commercial models of this kind, accessed via external interfaces as in the studies by Cherukuri et al. <cite id="qx6bt"><a href="#zotero%7C20217732%2F3HA5LPF7">(Cherukuri et al. 2025)</a></cite> and Pham et al. <cite id="n1b1u"><a href="#zotero%7C20217732%2FN9AAUZEZ">(Pham et al. 2024)</a></cite>, could not be used because of the archives' terms of use, and no in-house infrastructure for running powerful models was available at the start of this project. Running an open-weight model locally avoids these costs and keeps the transcripts on one's own hardware, but it requires considerably more computing time. In a timing test, the open-weight model Ministral 3 8B, run locally via Ollama on a consumer graphics card (8 GB VRAM), took an average of 2.2 seconds per chunk to generate up to five topic keywords for a random sample of 50 chunks. Extrapolated to the 47,255 chunks of the corpus, a single pass would take around 29 hours, compared to one to one and a half hours for a complete LDA run including import and preprocessing. Previous studies on the analysis of life history interviews with LLMs have been conducted on English-language interviews (<cite id="r0slq"><a href="#zotero%7C20217732%2F3HA5LPF7">(Cherukuri et al. 2025)</a></cite>; <cite id="hbcyt"><a href="#zotero%7C20217732%2F6HQ8ZVGC">(Trainin, Keydar, and Pinchevski 2026)</a></cite>). Comparable studies on German-language corpora are still scarce.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
However, the archives' terms of use do not permit sensitive life history data to be sent to providers' servers, so large models cannot be used via external providers. On most workstations, only small and generally less capable models can be run locally, and their computing time for a corpus of this size is also very long: extrapolated from a sample, the open-weight model Ministral 3 8B would require around 29 hours for a single pass over the corpus. Vector-based approaches such as BERTopic can be run locally, but for the reasons outlined above they are less suitable for the present research question. A key argument for classic LDA is that it runs on almost any current workstation and that the time required remains manageable: a complete run, from importing and preprocessing the corpus to computing the model, takes one to one and a half hours, while computing a model on an already preprocessed corpus takes between 30 minutes and one hour, depending on computing power. Spoken language requires iterative adjustments, since various preprocessing interventions affect the results; the impact of such changes must therefore be traceable. With LDA, this is possible via the parameters as well as the topic-word and topic-document distributions, whereas with LLMs the effects of changes to the prompt or the model are difficult to trace. A key feature of LDA that matches the research interest is that it computes the weights of all topics for each document, which makes it possible to examine correlations and patterns across topics. The decision to use LDA was made in 2022, shortly before LLMs such as ChatGPT became widely accessible. The considerations above nevertheless show that LDA still offers advantages over the alternatives today.

<!-- #endregion -->

<!-- #region citation-manager={"citations": {"3zxbo": [{"id": "20217732/XDEZMGN2", "source": "zotero"}], "epi3m": [{"id": "20217732/QR5LS2Y7", "source": "zotero"}], "oanjb": [{"id": "20217732/DWHZIAEB", "source": "zotero"}], "rrffe": [{"id": "20217732/DWHZIAEB", "source": "zotero"}], "ryes4": [{"id": "20217732/NGJ3HCW2", "source": "zotero"}], "szcqn": [{"id": "20217732/DWHZIAEB", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The use of LDA, however, entails risks as well as technical and conceptual weaknesses that must be taken into account and contextualized when applying the method. Although topic word lists may exhibit semantic coherence and thus be thematically interpretable, this does not guarantee that the interpreted theme is actually present in a document with a high weight for that topic (<cite id="epi3m"><a href="#zotero%7C20217732%2FQR5LS2Y7">(Chang et al. 2009)</a></cite>; <cite id="szcqn"><a href="#zotero%7C20217732%2FDWHZIAEB">(Carlsen and Ralund 2022)</a></cite>, p. 9). Since LDA, as a bag-of-words method, does not take word order into account (<cite id="ryes4"><a href="#zotero%7C20217732%2FNGJ3HCW2">(Blei, Ng, and Jordan 2003)</a></cite>, p. 994), the context-dependent meaning of words is disregarded as well. For instance, the model does not distinguish whether someone narrates a “Zuhause” (home) or negates it, as in “kein Zuhause mehr” (no longer a home). Patterns of co-occurring words can therefore indicate meanings, but the context must be checked in each individual case (<cite id="rrffe"><a href="#zotero%7C20217732%2FDWHZIAEB">(Carlsen and Ralund 2022)</a></cite>, p. 9). Moreover, smaller themes may be merged into a single topic, while larger themes may be split across several topics, since LDA assumes topics of roughly equal size (<cite id="oanjb"><a href="#zotero%7C20217732%2FDWHZIAEB">(Carlsen and Ralund 2022)</a></cite>, p. 5). Merged topics in particular amplify the first weakness, since a high weight does not reveal which of the merged themes is actually narrated in a given document. This is addressed through a scalable reading approach (<cite id="3zxbo"><a href="#zotero%7C20217732%2FXDEZMGN2">(Krautter 2024)</a></cite>), in which distant reading (the results of topic modeling) and close reading (the unaltered transcripts) are continuously related to each other. Combining this approach with grounded theory could provide a methodological framework for this iterative process (see [Computational Oral History](#anchor-chap-comp-oral)).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"wlgae": [{"id": "20217732/699XM8FV", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Another weakness is that LDA with a symmetric alpha treats all topics as equally probable a priori, which tends to produce topics of similar size (<cite id="wlgae"><a href="#zotero%7C20217732%2F699XM8FV">(Mimno et al. 2011)</a></cite>). The pipeline presented here addresses this by means of the optimization interval (see [The Final Topic Model](#anchor-sec-final-tm)).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"cct3p": [{"id": "20217732/IF7BCK5V", "source": "zotero"}], "emmso": [{"id": "20217732/EE7GSR9Z", "source": "zotero"}], "puqag": [{"id": "20217732/CQ6D4YB5", "source": "zotero"}], "x3itk": [{"id": "20217732/UM29IRL6", "source": "zotero"}], "x90vu": [{"id": "20217732/XDEZMGN2", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
In the context of this research, topic modeling is not employed to describe the corpus through its topics, but rather the topic-document distribution is used to identify relevant text passages on *Heimat*. By interpreting the topic word lists, it is possible to identify the topics that are thematically relevant to narratives of *Heimat* or *Beheimatung*. These topics can then be located in text passages and serve as entry points to relevant passages, which have to be verified through close reading. This is particularly advantageous when *Heimat* is addressed implicitly. Moreover, distant reading can be used to identify connections and patterns between different topics, since LDA calculates a weight for each topic in every text passage (<cite id="puqag"><a href="#zotero%7C20217732%2FCQ6D4YB5">(Hodel, Möbus, and Serif 2022)</a></cite>; <cite id="x3itk"><a href="#zotero%7C20217732%2FUM29IRL6">(König 2019)</a></cite>; <cite id="cct3p"><a href="#zotero%7C20217732%2FIF7BCK5V">(Althage 2022)</a></cite>; <cite id="x90vu"><a href="#zotero%7C20217732%2FXDEZMGN2">(Krautter 2024)</a></cite>; <cite id="emmso"><a href="#zotero%7C20217732%2FEE7GSR9Z">(Moretti 2000)</a></cite>).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["anchor-chap-comp-oral"] -->
### Computational Approaches to Oral History and Testimony
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"6iox4": [{"id": "20217732/GYVTICFJ", "source": "zotero"}], "hor7h": [{"id": "20217732/GP9Q4XV3", "source": "zotero"}], "jpict": [{"id": "20217732/LWB5MSJA", "source": "zotero"}], "lhvl9": [{"id": "20217732/72D4T9FI", "source": "zotero"}], "nqbhn": [{"id": "20217732/LWB5MSJA", "source": "zotero"}], "qmcgt": [{"id": "20217732/TSAGIF9P", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Numerous studies have addressed the question of how life history interviews can be analyzed using digital methods (<cite id="hor7h"><a href="#zotero%7C20217732%2FGP9Q4XV3">(Boyd and Larson 2014)</a></cite>; <cite id="6iox4"><a href="#zotero%7C20217732%2FGYVTICFJ">(Pagenstecher 2017)</a></cite>; <cite id="lhvl9"><a href="#zotero%7C20217732%2F72D4T9FI">(Leh 2023)</a></cite>). Byrne et al. <cite id="nqbhn"><a href="#zotero%7C20217732%2FLWB5MSJA">(Byrne et al. 2004)</a></cite> examined the application of computational methods for automatic speech recognition, named entity recognition, segmentation, and categorization to a corpus from the Shoah Foundation. In their design of a retrieval system, queries were to return a ranked list of the most highly weighted segments. Since the segments were aligned with the recordings via timestamps, this would have made it possible to trace results back to the original recordings (<cite id="jpict"><a href="#zotero%7C20217732%2FLWB5MSJA">(Byrne et al. 2004)</a></cite>, p. 427, 431f.). The automatic thematic segmentation of interviews was later pursued further, for example by Wagner et al. <cite id="qmcgt"><a href="#zotero%7C20217732%2FTSAGIF9P">(Wagner et al. 2022)</a></cite> (see [Chunking](#anchor-chap-chunking)).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"9zsjq": [{"id": "20217732/JMYGNNQL", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Blanke, Bryant, and Hedges (<cite id="9zsjq"><a href="#zotero%7C20217732%2FJMYGNNQL">(Blanke, Bryant, and Hedges 2020)</a></cite>) examined sentiment in the oral history interviews of the United States Holocaust Memorial Museum using a combination of supervised and unsupervised methods. They concluded that the lack of suitable training corpora is the main factor limiting the use of advanced methods in the digital humanities and developed an approach based on “distant supervision” to generate training data from smaller subsets.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"024pc": [{"id": "20217732/SMT6TLS8", "source": "zotero"}], "m3dc1": [{"id": "20217732/SMT6TLS8", "source": "zotero"}], "zx9fs": [{"id": "20217732/SMT6TLS8", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Möbus (<cite id="zx9fs"><a href="#zotero%7C20217732%2FSMT6TLS8">(Möbus 2020)</a></cite>) used LDA exploratively to identify text segments on a given topic in around 150 interviews from the LUSIR collection, which were subsequently analyzed through close reading. He concludes that topic modeling is a suitable exploratory tool for unstructured interview collections (<cite id="024pc"><a href="#zotero%7C20217732%2FSMT6TLS8">(Möbus 2020)</a></cite>, p. 178). However, it was not possible to trace results directly from the visualization back to the interview passages, and the text segments had to be extracted separately via the document-topic assignment (<cite id="m3dc1"><a href="#zotero%7C20217732%2FSMT6TLS8">(Möbus 2020)</a></cite>, p. 171).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"rlpfg": [{"id": "20217732/JP3U4DS5", "source": "zotero"}], "sl6ql": [{"id": "20217732/JP3U4DS5", "source": "zotero"}], "vy2u9": [{"id": "20217732/JP3U4DS5", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Ifergan et al. (<cite id="sl6ql"><a href="#zotero%7C20217732%2FJP3U4DS5">(Ifergan et al. 2024)</a></cite>) used BERTopic to identify central topics and their position over the course of the interviews in a corpus from the USC Shoah Foundation. The interviews examined were not open narrative interviews but followed a clear question-and-answer structure, whose segments served as the units to which topics were assigned (<cite id="vy2u9"><a href="#zotero%7C20217732%2FJP3U4DS5">(Ifergan et al. 2024)</a></cite>, p. 45). Each segment was assigned a single topic by the model. In their outlook, the authors propose applying the approach to interviews from different archives in order to explore shared and divergent narrative patterns (<cite id="rlpfg"><a href="#zotero%7C20217732%2FJP3U4DS5">(Ifergan et al. 2024)</a></cite>, p. 48).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"8j5ud": [{"id": "20217732/3HA5LPF7", "source": "zotero"}], "qt0z9": [{"id": "20217732/3HA5LPF7", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Recent studies have tested the application of LLMs to oral history collections. Cherukuri et al. (<cite id="qt0z9"><a href="#zotero%7C20217732%2F3HA5LPF7">(Cherukuri et al. 2025)</a></cite>) evaluated several models on a small, manually annotated test corpus and then applied the best-performing configuration to around 1,000 English-language interviews. For this purpose, the interviews were split into sentences, which were automatically classified by sentiment and assigned to six predefined thematic categories. While sentiment annotation proved relatively robust, thematic classification remained insufficient for historically complex narratives without human review (<cite id="8j5ud"><a href="#zotero%7C20217732%2F3HA5LPF7">(Cherukuri et al. 2025)</a></cite>, p. 22).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0mkzw": [{"id": "20217732/6HQ8ZVGC", "source": "zotero"}], "2f9sv": [{"id": "20217732/6HQ8ZVGC", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Trainin, Keydar, and Pinchevski (<cite id="0mkzw"><a href="#zotero%7C20217732%2F6HQ8ZVGC">(Trainin, Keydar, and Pinchevski 2026)</a></cite>) compared testimonies from the USC Shoah Foundation and the Fortunoff Archive at Yale with regard to their respective structures and comparability. The interviews were divided into question-and-answer segments, and topics were annotated using an LLM. Clear structural differences emerged, particularly at the beginning of the interviews, which can be attributed to the different institutional guidelines. Over the course of the interviews, however, the narrative rhythms converged, which is why the authors understand structuredness not as an institutional constant but as the result of the interaction between interviewers and interviewees (<cite id="2f9sv"><a href="#zotero%7C20217732%2F6HQ8ZVGC">(Trainin, Keydar, and Pinchevski 2026)</a></cite>, p. 54).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"2mru1": [{"id": "20217732/NTTCKAGE", "source": "zotero"}], "740pk": [{"id": "20217732/IF7BCK5V", "source": "zotero"}], "gy0pe": [{"id": "20217732/SZ7MC83I", "source": "zotero"}], "l8m8s": [{"id": "20217732/DSKH8Q69", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Already the transcription of an interview is an interpretation (<cite id="2mru1"><a href="#zotero%7C20217732%2FNTTCKAGE">(Niethammer [1985] 2012)</a></cite>, p. 50–52), and the same holds for transforming testimonies into data (<cite id="gy0pe"><a href="#zotero%7C20217732%2FSZ7MC83I">(Presner 2016)</a></cite>, p. 192–193). This also applies to topic modeling, which is not neutral but nevertheless systematic (<cite id="740pk"><a href="#zotero%7C20217732%2FIF7BCK5V">(Althage 2022)</a></cite>, p. 263). It follows, first, that the steps of data modeling must be disclosed (<cite id="l8m8s"><a href="#zotero%7C20217732%2FDSKH8Q69">(Giménez and Gillings 2026)</a></cite>) and, second, that the results must always remain traceable to the complete narratives.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"2j358": [{"id": "20217732/SMT6TLS8", "source": "zotero"}], "5po98": [{"id": "20217732/SMT6TLS8", "source": "zotero"}], "ssrjr": [{"id": "20217732/6HQ8ZVGC", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The studies presented provide a solid foundation for the aims of the pipeline presented here. With the exception of Möbus (<cite id="2j358"><a href="#zotero%7C20217732%2FSMT6TLS8">(Möbus 2020)</a></cite>), however, they work with English-language and thematically homogeneous collections; even the cross-archive comparison by Trainin, Keydar, and Pinchevski (<cite id="ssrjr"><a href="#zotero%7C20217732%2F6HQ8ZVGC">(Trainin, Keydar, and Pinchevski 2026)</a></cite>) concerns two archives devoted to the same subject. None of the studies considered has yet applied these methods to a cross-collection corpus of German-language interviews drawn from archives with different themes and research questions. For such collections, question-and-answer segments are only of limited use as units of analysis, and commercial language models are ruled out because of the sensitivity of the data. The work of Möbus (<cite id="5po98"><a href="#zotero%7C20217732%2FSMT6TLS8">(Möbus 2020)</a></cite>) provides the starting point for developing a complete pipeline.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"8xlbt": [{"id": "20217732/6HQ8ZVGC", "source": "zotero"}], "uob9d": [{"id": "20217732/LWB5MSJA", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
A central function of this pipeline is that topic weights can be traced directly back to the respective chunks in the original transcript, including speakers and timecodes, and that the entire interview can be accessed from there. The life history interview forms a narrative unit between interviewers and interviewees (<cite id="8xlbt"><a href="#zotero%7C20217732%2F6HQ8ZVGC">(Trainin, Keydar, and Pinchevski 2026)</a></cite>, p. 48, 54). Questions and interjections by the interviewers can introduce topics that the interviewees respond to; these responses thus provide important information that would not be recognizable from the wording of the answer alone, without the question (<cite id="uob9d"><a href="#zotero%7C20217732%2FLWB5MSJA">(Byrne et al. 2004)</a></cite>, p. 431). The questions therefore remain in the chunks during computation; at around 8.6 % of the text, however, their share of the corpus is small. Speaker information is not used for the computation but is displayed during close reading, so that it always remains clear who said what. Moreover, all decision-making steps and parameters must be disclosed in order to make the results traceable.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"ovs7v": [{"id": "20217732/4GB3GBXX", "source": "zotero"}], "qdkzb": [{"id": "20217732/8AIV92KZ", "source": "zotero"}], "raslr": [{"id": "20217732/DWHZIAEB", "source": "zotero"}], "tmcpu": [{"id": "20217732/8JGSE2WK", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Topic modeling is not intended to be used solely for compiling a final sample for qualitative analysis, but as an integral part of the entire research process. Working with topic modeling requires many iterative steps and a constant alternation between distant and close reading of the results, during which initial substantive insights into the research question already emerge. At the same time, this alternation compensates for the weaknesses of LDA outlined above, since close reading verifies whether the chunks actually address the interpreted theme (see [Excursus](#anchor-chap-excursus)). For qualitative analysis, it is therefore advisable to embed topic modeling in a methodological framework that pursues a similarly iterative and source-oriented approach while systematizing it: grounded theory, with its constant comparison and theoretical sampling (<cite id="qdkzb"><a href="#zotero%7C20217732%2F8AIV92KZ">(Glaser and Strauss 1967)</a></cite>; <cite id="tmcpu"><a href="#zotero%7C20217732%2F8JGSE2WK">(Nelson 2020)</a></cite>; <cite id="raslr"><a href="#zotero%7C20217732%2FDWHZIAEB">(Carlsen and Ralund 2022)</a></cite>; <cite id="ovs7v"><a href="#zotero%7C20217732%2F4GB3GBXX">(Franken 2026)</a></cite>). Elaborating such a methodological combination is part of the dissertation; the present article introduces the OHTM-Pipeline as the technical infrastructure for it.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"pj2w6": [{"id": "20217732/DDQTN947", "source": "zotero"}], "qrgls": [{"id": "20217732/WQIJRWL6", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Despite the existence of software solutions in the digital humanities that facilitate topic modeling without the need for programming expertise, such as the DARIAH Topic Explorer (<cite id="qrgls"><a href="#zotero%7C20217732%2FWQIJRWL6">(Simmler, Vitt, and Pielström 2019)</a></cite>) or the Leipzig Corpus Miner (<cite id="pj2w6"><a href="#zotero%7C20217732%2FDDQTN947">(Niekler, Wiedemann, and Heyer 2017)</a></cite>), their technical functionality remains limited and does not allow all relevant parameters to be adjusted. Furthermore, these tools do not offer the option of dividing the imported texts into smaller sections, known as “chunks”, which can be advantageous when working with extensive texts. Chunking is addressed in greater depth in the relevant chapter of the pipeline. Another hurdle was importing the data formats available for this study, since the files would first have had to be converted for the respective applications. This also applies to existing Python packages for LDA such as Gensim.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"y9gsa": [{"id": "20217732/ZBUIZSJ7", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Not only the import but also several steps of preprocessing, result presentation, and result combination had to be specifically adapted. The research data have particular characteristics that need to be taken into account when analyzing the results. Many of the transcripts contain timecodes that refer to the corresponding passage in the original video or audio recording. It is important to link the results of topic modeling with these metadata, which is not possible with solutions such as Gensim or the DARIAH Topic Explorer. Therefore, with the help of Dennis Möbus and based on his preliminary work, a dedicated topic modeling pipeline was developed for this research, tailored to the data and enabling all relevant options and settings of topic modeling: the OHTM-Pipeline (<cite id="y9gsa"><a href="#zotero%7C20217732%2FZBUIZSJ7">(Bayerschmidt 2025)</a></cite>).

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
## Going by OHTM-Pipeline

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Route Map: OHTM-Pipeline Structure
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0kl8m": [{"id": "20217732/ZBUIZSJ7", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The OHTM-Pipeline can be obtained via a GitHub repository (<cite id="0kl8m"><a href="#zotero%7C20217732%2FZBUIZSJ7">(Bayerschmidt 2025)</a></cite>) and it enables users to perform topic modeling based on LDA with MALLET locally on their own computer, so that sensitive and protected data, such as biographical interviews, can be processed in a secure working environment. The pipeline covers all necessary steps of topic modeling, from importing the data to evaluating the results, and offers numerous configuration options.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The pipeline operates via a central Python script, `main.py`, in which all relevant options are set, and the respective functions can be switched on or off using `True` or `False`. The functions of the pipeline can be divided into three sections: preprocessing, which controls the import of files into the pipeline and the preparation of the texts for topic modeling; modeling, which includes all functions and parameters relating to the calculation of topic models; and postprocessing, which enables the results to be displayed and analyzed. As soon as all the desired functions and parameters have been set, `main.py` is executed and the pipeline performs all steps automatically.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
from ohtm_pipeline.ohtm_pipeline.pipeline_function.pipeline import ohtm_pipeline_function
import os

''' Path Settings: '''
# Path to your mallet folder.
os.environ['MALLET_HOME'] = r'C:\\mallet-2.0.8' # does not work in the demo_main, just leave it, as it is
mallet_path: str = r'C:\mallet-2.0.8\bin\mallet' # does not work in the demo_main, just leave it, as it is


# Path to your output_folder.
output_folder: str = (r"./ohtm_pipeline/Demo")

# Set the path for your stop_word list.
stopword_file_name = "german_stopwords_standard.txt"

# Set the path to your sources. This must be the folder, where your documents are stored in another folder.
source_path: str = (r"Demo\demo_interviews")

source_folder = ["archive_1", "archive_2", "txt_files"]

""" Topic Modeling Settings: """

load_ohtm_file = True
load_file_name = "demo_ohtm_file_trained"

create_ohtm_file = False
save_ohtm_file = False
save_name = "demo_ohtm_file_trained"

# You need to set a save_name and set the option save_json to True to save the model
save_model = False # does not work in the demo_main, just leave it, as it is

use_preprocessing = False

# If you don't want to chunk your documents, set use_chunking to True and chunk_setting to 0
use_chunking = False
chunk_setting = 20

use_topic_modeling = False # does not work in the demo_main, just leave it, as it is
topics = 10 # does not work in the demo_main, just leave it, as it is

save_top_words = True
number_of_words = 20

print_ohtm_file = True
print_ohtm_file_settings = True
show_bar_graph_corpus = True
show_heatmap_corpus = True
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
After installing Python, Java, and MALLET, which requires basic technical knowledge, the pipeline can be used without programming: only directories have to be specified and options switched on or off. Plain TXT files can be used directly; only if speaker labels are to be retained do they first need to be brought into the intended structure. The heart of the pipeline is the OHTM file, which contains a specially developed data structure for storing and using the data.

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["anchor-sec-ohtm-file-structure"] -->
### Compartments: OHTM File Structure
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The data structure combines interview transcripts, information, and references in one file. The file is re-created when new interviews are imported and forms the research corpus, which can be enriched in a subsequent step with all intermediate results, such as stopword removal, lemmatization, or chunking. To analyze narratives of *Beheimatung* and the resulting patterns and similarities in the individual text sections, it is important to relate the results of topic modeling to the interview transcripts in various ways. The fundamental component of the data structure is the individual sentence. What counts as a sentence depends on the file format: in CSV files, a sentence comprises all words between two timecodes; in TXT files, all words between two punctuation marks. The sentence boundaries thus result from the transcription rather than from spoken language (see [raw sentence length](#anchor-sec-raw-sentence)). Each sentence is extracted from its transcript and assigned a unique identifier for accurate referencing. This identifier enables the sentence to be correctly allocated to the appropriate interview and position within the transcript. The structure allows additional crucial information and metadata to be stored and accessed at the sentence level within the same file.

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The data frame is structured as a nested dictionary to create different levels of depth for storing the information. With the dictionary keys, all the necessary information can be retrieved and combined. On the top level, the OHTM file contains six entries. First, `corpus`, which contains all the imported transcripts. Two entries contain the results of topic modeling: the distribution of the topics for every chunk in `weight` and the word lists of the calculated topics in `words`. The entry `stopwords` contains the list of words that were removed during preprocessing, and `settings` stores all metadata, parameters, and variables. Finally, the entry `topic_labels` stores individual labels for the topics as well as the grouping of topics into clusters. 
<!-- #endregion -->

```python deletable=true editable=true jdh={"module": "object", "object": {"source": ["Schematic structure of the OHTM file's data structure"]}} slideshow={"slide_type": ""} tags=["hermeneutics", "figure-ohtm-strcture-*"]
from IPython.display import Image, display
metadata = {"jdh": {"module": "object", "object": {"type": "image",
            "source": ["Data structure of the OHTM file"]}}}
display(Image("./media/ohtm_file_data_structure_slim.png", width=800), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Since the keys in all entries are built from the archive name and the `interview_id`, the entries share the same structure, which makes it possible to relate the results across entries.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
from ohtm_pipeline.ohtm_pipeline.basic_functions.save_load import load_json_function
output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)

interview_id = "adg0620"
archive = "adg"
chunk = 5
topic = 5

print(ohtm_file["weight"][archive][interview_id][str(chunk)][str(topic)])
print(ohtm_file["words"][str(topic)][:10])
print("Chunks")
for sents in ohtm_file["corpus"][archive][interview_id]["sent"]:
    if ohtm_file["corpus"][archive][interview_id]["sent"][sents]["chunk"] == chunk:
        print(ohtm_file["corpus"][archive][interview_id]["sent"][sents]["raw"])

```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
#### Corpus entry
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
All imported interview transcripts are stored at the `corpus` level, divided according to the archives. The lowest level is formed by individual sentences, which are saved with relevant information and metadata. For the corpus used in this study (see [Corpus](#anchor-chap-corpus)), the following table shows the number of interviews and collections per archive.
<!-- #endregion -->

<!-- #region deletable=true editable=true jdh={"module": "object", "object": {"source": ["Corpus archives, including the number of interviews"]}} slideshow={"slide_type": ""} tags=["table-corpus-*"] -->
**Table 1: Interviews and collections per archive in the research corpus.**

| Archive | Collections | Interviews | Share |
|---|---:|---:|---:|
| ADG | 25 | 681 | 68.7 % |
| ZWA | 2 | 180 | 18.2 % |
| HAI | 1 | 45 | 4.5 % |
| WdE | 3 | 38 | 3.8 % |
| CDG | 1 | 23 | 2.3 % |
| MFL | 1 | 14 | 1.4 % |
| FVV | 1 | 10 | 1.0 % |
| **Total** | **34** | **991** | **100.0 %** |


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The information stored for each sentence includes its `raw` form, as found in the transcript, and its `cleaned` form after preprocessing. This makes it possible to trace the results back to the unprocessed sentences during the analysis. In addition, each sentence contains a speaker label, provided that the transcript is a CSV file from OHD or that the TXT files have been restructured to mark the speakers, so that it can be determined whether a sentence was spoken by the interviewer or the interviewee. Timecodes are also saved, along with the chunk to which the sentence belongs.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
On the level above, each sentence is assigned a numerical identifier that determines its position within the original transcript. On this basis, the original text can be reconstructed in either its raw or its processed form. This level also records whether the interview was included in the training of the topic model or inferred by a pretrained model. If the interview was anonymized for the OHTM file, this information is stored here as well; this level can also hold additional metadata added at a later stage. The archive from which the interview originates forms the level above.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "figure-ohtm-file-corpus-*"]
from IPython.display import Image, display
metadata = {
    "jdh": {
        "module": "object",
        "object": {
            "type": "image",
            "source": [
                "File structure of the corpus level in the OHTM file"
            ]
        }
    }
}
display(Image("./media/ohtm_file_corpus.png", width=600), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "anchor-chap-words-entry"] -->
#### Words entry
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0w6ys": [{"id": "20217732/HGJPHBR2", "source": "zotero"}], "1xefx": [{"id": "20217732/BLCW8FH6", "source": "zotero"}], "40a2u": [{"id": "20217732/ZIGUYY9P", "source": "zotero"}], "7vr81": [{"id": "20217732/F8E46RVN", "source": "zotero"}], "f4c51": [{"id": "20217732/M2QTZUFP", "source": "zotero"}], "iezf4": [{"id": "20217732/K9PXZS6X", "source": "zotero"}], "t6uri": [{"id": "20217732/NGJ3HCW2", "source": "zotero"}], "um70l": [{"id": "20217732/699XM8FV", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->

The topic word distribution of the individual topics is saved under `words`. In theory, every word of the dictionary is assigned a weight for each topic (<cite id="t6uri"><a href="#zotero%7C20217732%2FNGJ3HCW2">(Blei, Ng, and Jordan 2003)</a></cite>, p. 996). The MALLET wrapper used in this pipeline, originally from the Gensim library, saves the first 1,000 words per topic by default. In the results for this corpus, at most 500 words have a value above 0, which is due to rounding within the code. Many studies interpret topics based on the first 5 to 30 words of the topic word list (<cite id="7vr81"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>, p. 57–59; <cite id="40a2u"><a href="#zotero%7C20217732%2FZIGUYY9P">(Newman et al. 2010)</a></cite>; <cite id="um70l"><a href="#zotero%7C20217732%2F699XM8FV">(Mimno et al. 2011)</a></cite>; <cite id="1xefx"><a href="#zotero%7C20217732%2FBLCW8FH6">(Lau, Newman, and Baldwin 2014)</a></cite>; <cite id="iezf4"><a href="#zotero%7C20217732%2FK9PXZS6X">(Aletras and Stevenson 2013)</a></cite>; <cite id="f4c51"><a href="#zotero%7C20217732%2FM2QTZUFP">(Xing, Paul, and Carenini 2019)</a></cite>). Previous research has shown that an interpretation based on the first 30 to 100 words, depending on the topic, is useful for a differentiated interpretation <cite id="0w6ys"><a href="#zotero%7C20217732%2FHGJPHBR2">(Bayerschmidt and Möbus 2025)</a></cite>. To ensure maximum transparency and scalability, the default of 1,000 words per topic is retained in the OHTM-Pipeline, as less frequent words further down the list can also be informative for interpreting a topic.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
For this publication, however, the published file contains only the first 50 words of each topic. The topic words may include rare place or street names which, in combination with the interview IDs, could allow conclusions to be drawn about individual persons. The interviews are pseudonymized: the IDs refer to interviews on Oral-History.Digital, which can only be accessed after registration and approval by the respective archives. To avoid re-identification without an extensive manual review of all 1,000 words per topic, only the first 50 words per topic were published, and these were checked manually for identifying information. In addition, the German topic words were manually linked to their English translations to make them accessible to an international readership, which would not have been feasible for all 1,000 words per topic. This reduction applies only to the published file; the analysis itself was carried out on the complete data.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["figure-ohtm-file-words-*"]
from IPython.display import Image, display
metadata = {
    "jdh": {
        "module": "object",
        "object": {
            "type": "image",
            "source": [
                "File structure of the words level in the OHTM file"
            ]
        }
    }
}
display(Image("./media/ohtm_file_words.png", width=300), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
#### Weight-entry
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->

The topic distribution of the individual chunks is saved under “weight”. The structure of this entry follows the structure of “corpus”, so that the keys set for the archives and interviews are identical. In this way, the appropriate entries in “weight” can be clearly assigned to the individual interviews in “corpus”.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["figure-ohtm-file-weights-*"]
from IPython.display import Image, display
metadata = {
    "jdh": {
        "module": "object",
        "object": {
            "type": "image",
            "source": [
                "File structure of the weight level in the OHTM file"
            ]
        }
    }
}
display(Image("./media/ohtm_file_weights.png", width=600), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
#### Stopwords-entry
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
To maintain a record of which stopwords have been removed in which model, it is necessary to save the list of all stopwords under the `stopwords` entry. The stopwords are contained within a customizable TXT file, the content of which is transferred to this entry during the removal process. Consequently, the removed stopwords can be traced. In the case where the stopwords are not removed via a predetermined list but through the implementation of a threshold – that is to say, the frequency of how often a word appears in the given corpus – the words can be looked up in this particular entry. Nevertheless, the function for the elimination of stopwords by a threshold has not yet been published.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
from ohtm_pipeline.ohtm_pipeline.basic_functions.save_load import load_json_function
output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)

#Print the first 50 words of the stopword entry
print(ohtm_file["stopwords"][:50])
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
#### Settings-entry
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->


During preprocessing and modeling, many different settings are selected that describe the model in its entirety. These settings must be recorded and visible for transparency so that different models can be distinguished and analyzed. This also ensures that when enriching further interviews with this model, the identical preprocessing steps can be carried out, as the settings can be read directly from the OHTM file. These settings are saved in “settings”.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["figure-othm-file_settings-*"]
from IPython.display import Image, display
metadata = {
    "jdh": {
        "module": "object",
        "object": {
            "type": "image",
            "source": [
                "File structure of the settings level in the OHTM file"
            ]
        }
    }
}
display(Image("./media/ohtm_file_settings.png", width=800), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
#### JSON File
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->

It is important to mention that the OHTM-file is used as a Python dictionary within the single functions in the code and is converted to JSON for saving. This transformation occurs within each individual function, thereby enabling independent usage of each function. The creation of the OHTM file is accompanied by the generation of a nested dictionary containing all the distinct levels, which is thereafter converted into a JSON file. The file can now be saved. If additional functions have been selected, the JSON file undergoes conversion to a dictionary within the function, processing, and the resultant data is written back to a JSON file. The OHTM file is always saved in its JSON variant. These two different data types are a structural fragment from an earlier development phase, which is unfortunately irreversible. As a result, all keys that were originally integers are no longer changed when they are first converted to strings and when they are converted back to a dictionary. Consequently, the OHTM file contains only strings. This is important if relevant keys, such as topics, are to be accessed, so that they are also transferred as strings within the variable.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Travel Documents: Data Publication and Pseudonymization
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->


For the traceability and reproducibility of the research data and the results of topic modeling, it is important to be able to view all steps from the import of the transcripts to the analysis of the results. The selection of variables and settings, especially during preprocessing, does not follow a universal logic, but is strongly dependent on the research question and the composition of the corpus. They are an essential part of methodological critique and must therefore be accessible. This can be ensured by publishing them within the OHTM file.


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
However, publication of the entire OHTM file for the present corpus is not possible, as the terms of use of the archives do not permit passing on the transcripts to third parties without separate permission. Therefore, a pseudonymized version was created in which the entries `raw`, `cleaned`, and `speaker` were removed from `corpus`, and the number of topic words was limited to 50 (see the hermeneutic layer in [Words entry](#anchor-chap-words-entry)). Nevertheless, all results can still be traced back to the interviews. For this purpose, the pipeline offers the function of creating links to the interviews on Oral-History.Digital instead of the text and, if timecodes are available, directly to the corresponding passage.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "anchor-chap-preprocessing"] -->
### Preparing the Journey: Preprocessing
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
#### Problems with different text files and transcripts 
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"qrlyg": [{"id": "20217732/W3YEPUTB", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
This is an example of an Interview transcript from Archive Zwangsarbeit <cite id="qrlyg"><a href="#zotero%7C20217732%2FW3YEPUTB">(B. 2005)</a></cite>. When I started my research, some interviews were only available in PDF format.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "figure-za253-transcript-*"]
from IPython.display import Image, display
metadata = {
    "jdh": {
        "module": "object",
        "object": {
            "type": "image",
            "source": ["Transcript excerpt from the interview za253, p. 3"]
        }
    }
}
display(Image("./media/transcripts/za253_transcript_ger.png", width=600), metadata=metadata)
```

<!-- #region citation-manager={"citations": {"pg0cn": [{"id": "20217732/W3YEPUTB", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
After converting the file from PDF to TXT, some information, such as the headers and footers, timecodes, and headings and subheadings, had to be removed. The timecodes were not consistent and therefore could not be used for this study. To present the different steps clearly, two different pages of the transcript, p. 3 and p. 61, have been merged for the demonstration (<cite id="pg0cn"><a href="#zotero%7C20217732%2FW3YEPUTB">(B. 2005)</a></cite>, p. 3, 61).
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
text = open("./media/transcripts/za253_transcript_ger_S3_S61.txt", 'r', encoding="utf-8").read()
print(text)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
All this information must be removed for further processing. Since most of this information is on a separate line, the structure of the TXT file can be used to delete these lines with regular expressions. This was done in the text editor Notepad++, using the search-and-replace function for all open documents at the same time. After the text had been cleaned of unwanted content, it was restructured so that all sentences up to the next speaker change are on one line, with the speaker abbreviation at the start. The abbreviations were enclosed between two asterisks (*) so that the pipeline can identify and extract them.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
import re
text_1 = re.sub(r"^Band .*$", '',text, flags=re.MULTILINE)
text_2 = re.sub(r"\d{2}:\d{2}:\d{2} ", '',text_1, flags=re.MULTILINE)
text_3 = re.sub(r"^Zitierweise.*$", '',text_2, flags=re.MULTILINE)
text_4 = re.sub(r"^Übersetzung.*$", '',text_3, flags=re.MULTILINE)
text_5 = re.sub(r"^\d+[\., ].*$", '',text_4, flags=re.MULTILINE)
text_6 = (text_5.replace("{", "").replace("}", "").replace("[", "(").replace("]",")"))

print(text_6)
print("-----------------------------------------------")

interviewer = "Czerwiakowski, Ewa"
interviewe = "Bohle-Szacki, Helena"
text_7 = re.sub(interviewer,"*CE*",text_6)
text_8 = re.sub(interviewe,"*HBS*",text_7)
text_9 = re.sub(r"\*HBS:\*","*HBS*:",text_8)
text_10 = re.sub(r"\n","",text_9)
text_11 = re.sub(r"(\*(.*?)\*)", r"\n\1", text_10)

print(text_11)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
This restructuring is very time-consuming, especially with different archives or layouts. Thanks to OHD's infrastructure, it is possible to obtain most interview transcripts directly from OHD in a standardized data structure. The transcripts in CSV or ODT format were provided by individual archives on request. The files are structured in such a way that the first column contains the tape number for older interviews, the second column the timecodes, the third column the speaker label, and the fourth column the sentences of the transcript. The files are the time-aligned transcripts that are used as subtitles. These files can be fed directly into the pipeline without prior restructuring.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "anchor-sec-heimat", "table-file-formats-*"] -->
**Table 2: File formats of the interview transcripts per archive.**

| Format | ADG | ZWA | HAI | WdE | CDG | MFL | FVV |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSV | 674 | 0 | 0 | 22 | 23 | 0 | 0 |
| TXT | 7 | 180 | 45 | 16 | 0 | 14 | 10 |

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
#### Packing the Suitcase: Building the Corpus

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->

During the file import, the interviews are imported into the pipeline and, depending on their file format, processed. A distinction is made here between TXT and CSV/ODT.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
# This code has no function and is for illustration purposes only
def ohtm_file_creation_function(source: list = "", source_path: str = "",
                                speaker_txt: bool = True, folder_as_archive: bool = False):

    # This sections creats the raw dictionary, with the different layers and settings.
    ohtm_file = {"corpus": {}, "weight": {}, "words": {}, "stopwords": {}, "correlation": {}, "settings": {}}
    ohtm_file["settings"]["interviews"] = {}
    ohtm_file["settings"]["interviews"]["total"] = 0
    ohtm_file["settings"]["interviews_trained"] = {}
    ohtm_file["settings"]["interviews_inferred"] = {}
    ohtm_file["settings"]["topic_modeling"] = {}
    ohtm_file["settings"]["topic_modeling"]["trained"] = "False"
    ohtm_file["settings"]["topic_modeling"]["inferred"] = "False"
    ohtm_file["settings"]["preprocessing"] = {}
    ohtm_file["settings"]["preprocessing"]["preprocessed"] = "False"
    ohtm_file["settings"]["preprocessing"]["stopwords_removed"] = "False"
    ohtm_file["settings"]["preprocessing"]["lemma"] = "False"
    ohtm_file["settings"]["preprocessing"]["chunked"] = "False"
    ohtm_file["settings"]["preprocessing"]["chunk_setting"] = "None"
    ohtm_file["settings"]["anonymized"] = {}
    ohtm_file["settings"]["anonymized"]["anonymized"] = "False"
    ohtm_file["settings"]["anonymized"]["exceptions"] = ()
    ohtm_file["settings"]["ohtm_file_version"] = 0.8

    # The documents are loaded from the source_path by creating the path to the folder in the source path.
    # The Iteration loads every single dokument and transforms it into the dictionary.

    for folder in source:   # loads every folder in the source_path folder.
        archive_id_name_folder = (str(folder)).lower()
        folder_path = os.path.join(source_path, folder)  # creating the path to the single folders.
        print(folder_path)
        for file in os.listdir(folder_path):  # creats the path and loads the files within the folders.
            print(file)
            file_path = os.path.join(folder_path, file)

            # The code checks, if the file is a .txt, .ods. or .csv file. The different files are processed differently.
            # load the .txt file. For this code, a .txt file with an interview requires a special processing.
            # Especially for masking the speakers. This is shown in the readme.txt
            # If you only have plan text, without a speaker, set the settings of speaker to False.

```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The interview IDs are formed from the file name in this step. In the data used here, the archive abbreviation forms the first three characters of the file name, following the naming convention of OHD. For example, the file “ADG0001.csv” became the Interview “ADG0001” inside the archive “ADG”. Generally, in the algorithm, the information about the archive can be obtained from the folder name. A different sub-function is selected depending on the file extension. The TXT files are first pre-structured during import by replacing all punctuation marks with a “.”, which can later be used to separate the individual sentences. The content of the TXT file is then separated at the line breaks to obtain the individual lines, which consist of a speaker abbreviation and the subsequently spoken sentences. The speaker abbreviation is masked at the “*”, set as a variable, and deleted from the sentence. The subsequent sentences are separated at the “.” and created as a consecutive number under “sent” and saved in the “raw” entry. This includes abbreviations. The set speaker variable is then stored in “speaker”. This is only possible by previous restructuring using regex. The masking of the speaker’s abbreviations is set by default but can also be set to “False” if the text does not contain any speakers. This means that sources other than interviews can also be used with this pipeline. If this is set to “False”, the respective line is not scanned, and the variable is created as an empty entry for each sentence. During the import, the total number of interviews and the interviews per archive are saved under "settings".
<!-- #endregion -->

```python editable=true slideshow={"slide_type": ""}
# This code has no function and is for illustration purposes only
file = "test.test"  
if file.split(".")[1] == "txt":
        try:
            text = open(os.path.join(folder_path, file), 'r', encoding='UTF-8').read()
        except UnicodeDecodeError:
            try:
                text = open(os.path.join(folder_path, file), 'r', encoding='UTF-8-sig').read()
            except UnicodeDecodeError:
                try:
                    text = open(os.path.join(folder_path, file), 'r', encoding='UTF-16-le').read()
                except UnicodeDecodeError:
                    try:
                        text = open(os.path.join(folder_path, file), 'r', encoding='UTF-16-be').read()
                    except UnicodeDecodeError:
                        text = open(os.path.join(folder_path, file), 'r', encoding='ANSI').read()
                        text = text.encode('UTF-8')
                        text = text.decode('UTF-8', 'ignore')

        text_unified = (text.replace('!', '. ').replace('?', '. ').replace(';', '. ').replace('...,', ', ').replace(
            '..,', ', ').replace('"', ' ').replace("'", ' ').replace(" - ", " "))

        text_split = text_unified.split('\n')
        interview_id = file.split(".")[0].lower()
        if folder_as_archive:
            archive_id = archive_id_name_folder
        else:
            archive_id = file[:3].lower()
        if archive_id not in ohtm_file["corpus"]:
            ohtm_file["corpus"][archive_id] = {}
            ohtm_file["settings"]["interviews"][archive_id] = 0
        ohtm_file["corpus"][archive_id][interview_id] = {}
        ohtm_file["settings"]["interviews"][archive_id] = (ohtm_file["settings"]["interviews"][archive_id])+1
        ohtm_file["settings"]["interviews"]["total"] = (ohtm_file["settings"]["interviews"]["total"])+1
        ohtm_file["corpus"][archive_id][interview_id]["sent"] = {}
        ohtm_file["corpus"][archive_id][interview_id]["model_base"] = {}
        ohtm_file["corpus"][archive_id][interview_id]["anonymized"] = False
        sent_number = 1
        for line in text_split:
            if len(line) == 1:
                print("line is zero")
            else:
                if speaker_txt:
                    try:
                        line = line.lstrip('\ufeff')
                        speaker = re.findall(r"^\*(.*?)\*[ ]", line)[0]
                    except IndexError:
                        speaker = speaker
                text = re.sub(r"<(.*?)>[ ]", "", line)
                text = re.sub(r"\*(.*?)\*[ ]", "", text)
                sent_split = text.split(". ")
                for sent in sent_split:
                    ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number] = {}
                    ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["raw"] = str(sent)
                    ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["time"] = {}
                    ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["tape"] = {}
                    ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["cleaned"] = {}
                    ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["speaker"] = {}
                    if speaker_txt:
                        ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["speaker"]\
                            = str(speaker)
                    ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["chunk"] = {}
                    sent_number += 1
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Importing CSV files does not differ significantly from TXT files. Each line can be processed directly without prior separation and created as a consecutive number under “sent” and saved under “raw”. The speaker’s abbreviations do not have to be masked from the strings but can be set directly from the corresponding column of the file as a variable for the following sentence. The big advantage is that we get another variable via the CSV files, namely the timecodes, which come from the time-aligned transcripts. These are saved under “time”. The difference between the CSV files and TXT files is the definition of one sentence. In the TXT files, a sentence follows the structure of all words between two punctuation marks. In the CSV file, a sentence contains all words and punctuations between two timecodes. This is advantageous, because the timecode defines the start of a sentence and allows us to trace it directly back to the original interview recordings.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
# This code has no function and is for illustration purposes only
file = "test.test"  
if file.split(".")[1] == "csv":
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        interview = csv.reader(csvfile, delimiter="\t", quotechar= None)
        next(interview) # Skips the first line, the header line of the file.
        interview_id = (file.split(".")[0].split("_")[0]).lower()
        if folder_as_archive:
            archive_id = archive_id_name_folder
        else:
            archive_id = (file[:3]).lower()
        if archive_id not in ohtm_file["corpus"]:
            ohtm_file["corpus"][archive_id] = {}
            ohtm_file["settings"]["interviews"][archive_id] = 0
        if interview_id not in ohtm_file["corpus"][archive_id]:
            ohtm_file["corpus"][archive_id][interview_id] = {}
            ohtm_file["settings"]["interviews"][archive_id] = (ohtm_file["settings"]["interviews"][archive_id]) + 1
            ohtm_file["settings"]["interviews"]["total"] = (ohtm_file["settings"]["interviews"]["total"]) + 1
            ohtm_file["corpus"][archive_id][interview_id]["sent"] = {}
            ohtm_file["corpus"][archive_id][interview_id]["model_base"] = {}
            sent_number = 1
        for line in interview:
            text = line[3]
            text2 = str(text)
            text_cleaned = re.sub(r"<(.*?)>", " ", text2)
            ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number] = {}
            ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["raw"] = str(text_cleaned)
            ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["speaker"] = {}
            ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["speaker"] = str(line[2])
            ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["time"] = {}
            ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["time"] = str(line[1])
            if str(line[0]) == "":
                ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["tape"] = "1"
            else:
                ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["tape"] = str(line[0])
            ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["cleaned"] = {}
            ohtm_file["corpus"][archive_id][interview_id]["sent"][sent_number]["chunk"] = {}
            sent_number += 1
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
##### Try it out



<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The variable source can be used to choose between 3 different example transcripts to see how the import splits the OHTM file text. A distinction can be made here between TXT and CSV files.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
from ohtm_pipeline.ohtm_pipeline.basic_functions.ohtm_file_creation import ohtm_file_creation_function
source_path = "./media/transcripts/interviews"
source = ["zwa"] # "adg", "wde"

ohtm_file = ohtm_file_creation_function(source = source, source_path = source_path, speaker_txt = True, folder_as_archive = True)
print(ohtm_file)

```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
#### Balancing the Luggage: Normalization and Shaping the Text
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"4o0pu": [{"id": "20217732/5KWU92SD", "source": "zotero"}], "6bt6s": [{"id": "20217732/WHIQW7ZF", "source": "zotero"}], "jr22b": [{"id": "20217732/57DGI79N", "source": "zotero"}], "w81g5": [{"id": "20217732/F8E46RVN", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->


Before the actual topic modeling process starts, it has proven useful to preprocess the text in its form as sentences. This involves removing punctuation marks, converting all words to lowercase, removing stop words, and lemmatizing words. The aim of this very strong intervention in the texts is to obtain semantically clear topics that are as easy to interpret as possible (<cite id="w81g5"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>, p. 26f.) Results without this preprocessing can appear very noisy and incomprehensible for human interpretation, as conjunctions and prepositions, for example, are very present in almost all topics. In Möbus et al. 2026, the influence of the individual steps on the results of topic modeling on life history interviews was examined in detail (<cite id="4o0pu"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, p. 9-14.). However, preprocessing is not uncontroversial (see <cite id="6bt6s"><a href="#zotero%7C20217732%2FWHIQW7ZF">(Rawson and Muñoz 2019)</a></cite>) and there are suggestions not to remove stop words for the calculation of the topics in order not to anticipate these structures, but to filter them from the topic word lists only during interpretation (<cite id="jr22b"><a href="#zotero%7C20217732%2F57DGI79N">(Schofield, Magnusson, and Mimno 2017)</a></cite>). Preprocessing does not follow any set standards, as the individual options depend on the research question and the composition of the corpus. It is important to carefully weigh the individual steps, to evaluate the influences on the results and, in the end, to disclose transparently and comprehensibly why interventions and options were chosen. To foster reusability and replicability, preprocessing steps are saved in “settings”.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Within the pipeline, the individual archives and interviews are iterated in the preprocessing function and the records in “raw” are cleaned with the respective selected preprocessing steps and the result is saved in “cleaned”.
<!-- #endregion -->

```python editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
# This code has no function and is for illustration purposes only
def preprocessing(ohtm_file, stoplist_name: str = "",
                  allowed_postags_settings=None,
                  by_list: bool = False, by_particle: bool = False, by_threshold: bool = False, threshold: int = 0.5,
                  lemma: bool = False, pos_filter_setting: bool = False, stop_words: list = "",
                  infer_new_documents: bool = False, spacy_model: str = "", stopword_removal_by_spacy: bool = False,
                  working_folder: str = ""
                  ):

    if allowed_postags_settings is None:
        allowed_postags_settings = ['NOUN', 'PROPN', 'VERB', 'ADJ', 'NUM', 'ADV']

    ohtm_file = convert_ohtm_file(ohtm_file)

    if lemma:
        try:
            spacy_model_load = spacy.load(spacy_model, disable=['parser', 'ner'])
        except ValueError:
            print("You need a spacy model name")
            exit()
        except OSError:
            print("Your spacy model name is not correct")
            exit()
    if stopword_removal_by_spacy:
        try:
            spacy_model_load = spacy.load(spacy_model, disable=['parser', 'ner'])
            stop_list_spacy = spacy_model_load.Defaults.stop_words
        except ValueError:
            print("You need a spacy model name")
            exit()
        except OSError:
            print("Your spacy model name is not correct")
            exit()
    if by_particle:
        print("Stopwords removal by particle is not included so far")
    if by_list:
        if infer_new_documents:
            stoplist = stop_words
        else:
            stoplist = open(os.path.join(working_folder, stoplist_name), encoding='UTF-16', mode='r').read().split()
        stoplist = [word.lower()for word in stoplist]

    sent_length = []
    processed_interviews = 0
    print("Preprocessing started " + str(ohtm_file["settings"]["interviews"]["total"]) + " interviews")
    for archive in ohtm_file["corpus"]:
        for interview in ohtm_file["corpus"][archive]:
            for sent_nr in ohtm_file["corpus"][archive][interview]["sent"]:
                text = copy.deepcopy(ohtm_file["corpus"][archive][interview]["sent"][sent_nr]["raw"])
                text = str(text)
                pre_line = preprocess_outstr(text)
                data_out = pre_line.split(" ")  # Tokenization
                data_out = [word.lower() for word in data_out]
                if by_list:
                    ohtm_file["settings"]["preprocessing"].update({"stopwords_removed": "True"})
                    ohtm_file["stopwords"] = stoplist
                    data_out = remove_stopwords_by_list(data_out, stoplist)
                if stopword_removal_by_spacy:
                    data_out = [word for word in data_out if word.lower() not in stop_list_spacy]
                    stop_list = [word for word in stop_list_spacy]
                    ohtm_file["stopwords"] = stop_list
                if lemma:
                    goldlist = [""]  # Placeholder for a goldlist, to exclude words from filtering.
                    data_out_lem = lemmatization(data_out,
                                                 spacy_model_load,
                                                 goldlist,
                                                 pos_filter=pos_filter_setting,
                                                 allowed_postags=allowed_postags_settings)
                    data_out = data_out_lem
                    ohtm_file["settings"]["preprocessing"].update({"lemma": "True"})
                    ohtm_file["settings"]["preprocessing"]["pos_filter"] = pos_filter_setting
                    ohtm_file["settings"]["preprocessing"]["allowed_postags"] = allowed_postags_settings
                else:
                    ohtm_file["settings"]["preprocessing"]["pos_filter"] = False
                    ohtm_file["settings"]["preprocessing"]["allowed_postags"] = []
                ohtm_file["corpus"][archive][interview]["sent"][sent_nr]["cleaned"] = data_out
                sent_length.append(len(data_out))
            processed_interviews += 1
            print(str(processed_interviews) + " out of " + str(ohtm_file["settings"]["interviews"]["total"]) +
                  " interviews are processed")

    sent_length = [word for word in sent_length if word != 0]
    sent_length.sort()
    max_length = sent_length[-1]
    min_length = sent_length[0]
    average_length = sum(sent_length) / len(sent_length)

    # Saves the settings in the dictionary.
    ohtm_file["settings"]["preprocessing"]["cleaned_length"] = {}
    ohtm_file["settings"]["preprocessing"]["cleaned_length"]["max_length"] = max_length
    ohtm_file["settings"]["preprocessing"]["cleaned_length"]["min_length"] = min_length
    ohtm_file["settings"]["preprocessing"]["cleaned_length"]["ave_length"] = average_length
    ohtm_file["settings"]["preprocessing"]["stopwords_by_list"] = by_list
    ohtm_file["settings"]["preprocessing"]["stop_words_by_particle"] = by_particle
    ohtm_file["settings"]["preprocessing"]["stop_words_by_threshold"] = by_threshold
    ohtm_file["settings"]["preprocessing"]["stop_words_by_spacy"] = stopword_removal_by_spacy
    ohtm_file["settings"]["preprocessing"]["stop_words_by_threshold"] = threshold
    ohtm_file["settings"]["preprocessing"]["lemmatization"] = lemma
    ohtm_file["settings"]["preprocessing"]["pos_filter_setting"] = pos_filter_setting
    ohtm_file["settings"]["preprocessing"].update({"preprocessed": "True"})

    ohtm_file = json.dumps(ohtm_file, ensure_ascii=False)

    return ohtm_file
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
First, all punctuation marks and unnecessary characters that are neither letters nor numbers are removed. The sentences are then separated into their individual tokens and written in lower case.

<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
# This code has no function and is for illustration purposes only
def preprocess_outstr(text):
    text = text.lower()  # lowercasing
    text_alpha = text
    alphabet = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U',
                'V', 'W', 'X', 'Y', 'Z', 'Ä', 'Ö', 'Ü', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
                'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'ä', 'ö', 'ü', '0', '1', '2', '3', '4',
                '5', '6', '7', '8', '9', 'ß', ' ', '*']
    punct_a = []   # Liste, in der Interpunktionszeichen gesammelt werden
    punct_b = ['/']   # Liste mit Schrägstrich

    for i in text_alpha:
        if i not in alphabet:
            if i not in punct_a:
                if i != '/' or '\t':
                    punct_a.append(i)
            if i in punct_a:
                continue
    text_norm = text   # Interpunktion entfernen
    for char in text_norm:
        if char in punct_a:
            text_norm = text_norm.replace(char, '')
        if char in punct_b:
            text_norm = text_norm.replace(char, ' ')

    text_clean = text_norm
    while '  ' in text_clean:
        text_clean = text_clean.replace('  ', ' ')   # überschüssige Leerzeichen entfernen

    return text_clean
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
#### Leaving Things Behind: Stopword Removal
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"3fh5m": [{"id": "20217732/5KWU92SD", "source": "zotero"}], "w6yyp": [{"id": "20217732/H66J89G4", "source": "zotero"}], "xju0h": [{"id": "20217732/XHYM5GXH", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
As interviews are a written form of spoken language, the topic results are very noisy without the removal of stopwords (<cite id="3fh5m"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 36–58). Without their removal, frequent words of oral narration such as “ja” (yes), “dann” (then), or “wir” (we) dominate the word lists of many topics, so that the topics hardly differ from one another and become difficult to interpret. A variety of methodologies exists for the construction of stopword lists <cite id="w6yyp"><a href="#zotero%7C20217732%2FH66J89G4">(Burns 2018)</a></cite>. The selection of words to be removed is dependent on the type of source used and the research interest. A life history interview is characterized by the presence of stopwords that would not be considered stopwords in other sources. These include words such as “sagen” (to say), “fragen” (to ask), “erinnern” (to remember), and the German words “Mann” (man) and “Frau” (woman). In German, “Mann” and “Frau” are also used to mean husband and wife and occur frequently in the narratives, as in “meine Frau” (my wife) or “mein Mann” (my husband). Due to their high frequency, these words appear in almost every topic. Removing them may, however, obscure gendered aspects of the narratives <cite id="xju0h"><a href="#zotero%7C20217732%2FXHYM5GXH">(D’Ignazio and Klein 2020)</a></cite>. The gender of the interviewees was not considered in the analysis, and the selection of interviewees lay with the respective collections. The removal of stopwords is not a one-off process; it starts from a general list, which is then extended on the basis of noise in the word lists of the computed topics. The decisions are thus made close to the research process and the research interest. To ensure transparency, it is therefore important that the complete list of removed stopwords is included in the OHTM file. In addition to this list, the MALLET wrapper applies MALLET's default English stopword list during import, which is not included in the OHTM file. It removed a further 27,452 tokens (0.6 % of the corpus), mostly German words spelled like English stopwords, such as “name” (name), “brief” (letter), “not” (hardship), or “see” (lake), and filler words such as “okay” and “oh”.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The stopword list used in this study was created by adapting two existing lists: the stop list provided by [MAXQDA](https://www.maxqda.com/help-mx22-dictio/stop-lists) and a list from a [GitHub repository](https://github.com/solariz/german_stopwords) originally compiled for web projects and search engines. Both lists were first reviewed and adapted to the research project. The combined list was used to compute an initial model, and the first 50 words of each topic were examined for noise words, which were then added to the list. This procedure was repeated until the stopword list was suitable for the research question. Stopwords can currently be removed in two ways: either with a separate stopword list provided as a TXT file, which can easily be added, or with the stopword removal integrated in the spaCy library.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"ar40f": [{"id": "20217732/IF7BCK5V", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "anchor-sec-herr-frau"] -->
In German, the form of address for a woman, "Frau" (Mrs./Ms.), is the same word as "Frau" (woman, wife), so that removing the form of address as a stopword also removed the word for woman. The corresponding form of address for men, "Herr" (Mr./Sir), was not removed in the final model, which results in an asymmetry: male forms of address remain in the topics, while female ones do not, possibly leading to an overrepresentation of "Herr" within the topics. This problem highlights a weakness of the method. It is not possible to simply add a word to the stopword list and obtain the same model without this word. As already mentioned, the individual parameters have a considerable influence on the results. In one test, "Herr" and its plural "Herren" were added to the stopword list and a model was calculated with otherwise unchanged settings (see [Reproducibility and Stability](#anchor-chap-stability)). While most topics remained largely constant in content, their numbering changed, which makes a direct comparison more difficult (<cite id="ar40f"><a href="#zotero%7C20217732%2FIF7BCK5V">(Althage 2022)</a></cite>, p. 265). In addition, a new "mix" of different topics also results in different distributions. This also affected topics 44 and 85, which are central to this study.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
# This code has no function and is for illustration purposes only
# preprocessing
# Select just ONE of those two:
stopword_removal_by_stop_list = False
stopword_removal_by_spacy = False
if stopword_removal_by_stop_list:
    ohtm_file["settings"]["preprocessing"].update({"stopwords_removed": "True"})
    ohtm_file["stopwords"] = stoplist
    data_out = remove_stopwords_by_list(data_out, stoplist)
if stopword_removal_by_spacy:
    data_out = [word for word in data_out if word.lower() not in stop_list_spacy]
    stop_list = [word for word in stop_list_spacy]
    ohtm_file["stopwords"] = stop_list
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
#### Traveling Light: Lemmatization
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->


As the algorithm only compares the words with each other using the character strings during the calculation of the topic model, inflected word forms are not recognized as identical but as different words. This means that the same words appear several times in different inflections in the topics. This can be solved with the help of lemmatization by tracing all words back to their base form (lemma). Furthermore, the words can be cleaned using part-of-speech filters (POS filters) by removing all words of a certain word type from the texts. 
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Within the OHTM pipeline, lemmatization, as well as part-of-speech (POS) tagging and filtering, is facilitated by the SpaCy library. The aforementioned filtering process can lead to complications, particularly in the context of dialectical words, which are frequently not recognized by the pipeline, erroneously assigned, and consequently eliminated. The resolution to this issue can be achieved through the establishment of a list of words that should be excluded from the filtering process. The function of an "exception list" is to be implemented in the future.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
# This code has no function and is for illustration purposes only
def lemmatization(sentence, nlp_model, goldlist, pos_filter: bool = True,
                  allowed_postags=['NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'PRON','ADP', 'DET', 'AUX', 'NUM', 'SCONJ', 'CCONJ', 'X']):

    doc = nlp_model(" ".join(sentence))
    if pos_filter:
        sentence_lemmatized = [token.lemma_ for token in doc if token.pos_ in allowed_postags or token.lemma_ in goldlist]
    if not pos_filter:
        sentence_lemmatized = [token.lemma_ for token in doc]

    sentence_lemmatized_out = [word for word in sentence_lemmatized]

    return sentence_lemmatized_out
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["anchor-chap-chunking"] -->
#### Traveling in Groups: Chunking by Words
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"c0jre": [{"id": "20217732/4GB3GBXX", "source": "zotero"}], "m15ri": [{"id": "20217732/FLVTFWBS", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The division of very long texts into smaller sections, so-called chunks, enables a finer-grained analysis and allows topic weights to be traced back to specific passages of a transcript. As previously outlined, topic modeling uses the bag-of-words approach to calculate topics and to compare documents and the co-occurrence of words with each other. Keeping the texts in their original form would turn a transcript of more than 60 pages into a single bag of words. To address the research question, the topic-document distribution is used to identify passages in which topics related to *Beheimatung* are assigned a high weight. In this pipeline, one main purpose of topic modeling is to retrieve a sample for qualitative analysis (<cite id="c0jre"><a href="#zotero%7C20217732%2F4GB3GBXX">(Franken 2026)</a></cite>; <cite id="m15ri"><a href="#zotero%7C20217732%2FFLVTFWBS">(Baumer et al. 2017)</a></cite>). Without chunking, the result would be the topic-document distribution for the entire interview transcript. While this may be beneficial for specific research questions, it is not suitable for the present research. The retrieved passages are then read and examined qualitatively and therefore need to be short enough to remain focused and manageable.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"6tfb6": [{"id": "20217732/F8E46RVN", "source": "zotero"}], "907zs": [{"id": "20217732/TSAGIF9P", "source": "zotero"}], "fad45": [{"id": "20217732/TSAGIF9P", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Chunking is a common practice in other academic disciplines, for example in literary studies. Literary texts may be divided into sections in a variety of ways, including chapters, paragraphs, or pages. This approach is based on forming thematically related units in order to depict and preserve specific contexts within each unit (<cite id="6tfb6"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>, p. 17f., 26f.). Nevertheless, given that life history interviews are unstructured texts that may contain substantial thematic leaps, thematic boundaries and transitions cannot be clearly determined. Even in manual annotation, different annotators place the boundaries differently (<cite id="907zs"><a href="#zotero%7C20217732%2FTSAGIF9P">(Wagner et al. 2022)</a></cite>, p. 6816). Using English-language testimonies of Holocaust survivors, Wagner et al. <cite id="fad45"><a href="#zotero%7C20217732%2FTSAGIF9P">(Wagner et al. 2022)</a></cite> examined various automatic methods for detecting thematic transitions. Although these methods improved boundary detection compared to uniform segmentation, they had little effect on the topics subsequently assigned to the segments. For the question of which topics occur in a segment, the exact placement of the boundaries is therefore of minor importance. For this reason, rather than a technically complex procedure for detecting thematic boundaries, which would also require annotated training data, a simpler and more transparent procedure based on fixed units was chosen for the present pipeline, in which the division is based on a predefined number of either words or sentences.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "anchor-sec-raw-sentence"] -->
##### **`raw` sentence length**
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->


The type of chunking and the point at which the texts are chunked have a significant influence on the final chunk length. To better understand this influence, it is necessary to examine the actual length of the sentences stored as individual `raw` entries in the OHTM file. The lengths vary considerably. The sentence boundaries in the OHTM file are not inherent to spoken language but result from the transcription: they were set either by the transcribers, following the conventions of the respective collection, or by the automatic time alignment. Differences in sentence length therefore also reflect different transcription practices across collections. In this graph, all sentences with more than 100 words have been removed.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "figure-raw-sentence-*"]
cut = True
BREITE = 600   # Bildbreite in Pixeln, hier für beide Varianten anpassen

from IPython.display import Image, display
if cut:
    metadata = {
        "jdh": {
            "module": "object",
            "object": {
                "type": "image",
                "source": ['Length of each "raw" sentence in the corpus, cut above 100 words']
            }
        }
    }
    display(Image("./media/fig_raw_length_cut.png", width=BREITE), metadata=metadata)
else:
    metadata = {
        "jdh": {
            "module": "object",
            "object": {
                "type": "image",
                "source": ['Length of each "raw" sentence in the corpus']
            }
        }
    }
    display(Image("./media/fig_raw_length.png", width=BREITE), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
##### **`cleaned` sentence length**
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->


A similar variance can be seen in the individual sentences after preprocessing, which are stored in `cleaned`. It should be noted that the sentences contained different numbers of stopwords, which were removed beforehand. In the final model, 0.46 % (8,243 of 1,793,325) of the cleaned sentences contain more than 20 words; these have been removed from the graph.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "figure-cleaned-sentence-*"]
# Change cut = False to see the uncut cleaned sentence length
cut = True
BREITE = 600   # Bildbreite in Pixeln

from IPython.display import Image, display
if cut:
    metadata = {
        "jdh": {
            "module": "object",
            "object": {
                "type": "image",
                "source": ['Length of each "cleaned" sentence in the corpus, cut above 20 words']
            }
        }
    }
    display(Image("./media/fig_cleaned_length_cut.png", width=BREITE), metadata=metadata)
else:
    metadata = {
        "jdh": {
            "module": "object",
            "object": {
                "type": "image",
                "source": ['Length of each "cleaned" sentence in the corpus']
            }
        }
    }
    display(Image("./media/fig_cleaned_length.png", width=BREITE), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
##### **Chunking by sentences**
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"7s6pm": [{"id": "20217732/CQ6D4YB5", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->


In previous research, 25 sentences proved to be a suitable number for subdividing interviews (<cite id="7s6pm"><a href="#zotero%7C20217732%2FCQ6D4YB5">(Hodel, Möbus, and Serif 2022)</a></cite>, p. 198). However, this chunking was carried out using the `raw` sentences, i.e., the sentences prior to preprocessing. Forming chunks of 25 sentences each results in chunks that mostly contain between 20 and 300 tokens after preprocessing. For the qualitative examination of the retrieved passages, however, chunks should be of comparable length, so that passages of similar scope are compared and evaluated. Chunking based on sentences means that the chunks consist of different numbers of tokens. This is clearly illustrated in the following graph, in which chunks of 25 sentences each were formed. With the final preprocessing settings, 0.68 % (492 of 72,243) of these chunks consist of more than 300 tokens and were removed from the graph (`cut = True`).
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["figure-chunk-*", "hermeneutics"]
# Change cut = False to see the uncut chunk length
cut = True
BREITE = 600   # Bildbreite in Pixeln

from IPython.display import Image, display
if cut:
    metadata = {
        "jdh": {
            "module": "object",
            "object": {
                "type": "image",
                "source": ['Length of each chunk formed from 25 sentences, cut above 300 tokens']
            }
        }
    }
    display(Image("./media/fig_chunk_by_sentence_length_cut.png", width=BREITE), metadata=metadata)
else:
    metadata = {
        "jdh": {
            "module": "object",
            "object": {
                "type": "image",
                "source": ['Length of each chunk formed from 25 sentences']
            }
        }
    }
    display(Image("./media/fig_chunk_by_sentence_length.png", width=BREITE), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
##### **Chunking by words**
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->


The preceding considerations and results led to the chunking approach used in this pipeline. Its objective is to obtain preprocessed chunks of comparable size, so that the topic model is calculated on chunks of comparable length. Chunking is therefore performed only after preprocessing, by combining sentences on the basis of their number of tokens. This approach ensures a comparable distribution of tokens across the chunks. During chunking, complete sentences are always used, and chunks are formed only within an interview, not across multiple interviews. In addition to the fixed chunk size, a threshold of the chunk size plus one fifth is set. This allows fluctuations in the length of successive sentences to be balanced out. A sentence is still added to a chunk if the resulting chunk exceeds the specified number of tokens by no more than one fifth; otherwise, it starts the next chunk. With a chunk size of 100, for example, a chunk of 90 tokens followed by a sentence of 25 tokens becomes a chunk of 115 tokens, whereas a following sentence of 35 tokens starts a new chunk, and the current chunk is closed at 90 tokens. Most chunks therefore contain between 100 and 120 tokens. It is important to note that the chunks themselves are not saved in the OHTM file; instead, each sentence is assigned the number of the chunk to which it belongs after compilation. This is a distinctive feature of the pipeline, as the chunk size can be changed without re-importing or re-preprocessing the data. As chunks are formed from complete sentences and only the chunk number is stored, the speaker and timecode of each sentence are preserved when a chunk is traced back to the transcript (see [OHTM file structure](#anchor-sec-ohtm-file-structure)). Chunks deliberately extend across speaker turns, as questions and answers form a unit in the interview and an answer is often only comprehensible in light of the preceding question. In the qualitative analysis, the speaker labels nevertheless show who said what.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
# This function has no output in this fiedl and 
def chunking(ohtm_file, chunk_setting: int = 0):
    ohtm_file = convert_ohtm_file(ohtm_file)
    if chunk_setting != 0:
        for archive in ohtm_file["corpus"]:
            for interview in ohtm_file["corpus"][archive]:
                chunk_count = 0
                chunk_data = []
                for nr in range(1, (len(ohtm_file["corpus"][archive][interview]["sent"]) + 1)):
                    new_sent = copy.deepcopy(ohtm_file["corpus"][archive][interview]["sent"][str(nr)]["cleaned"])
                    if len(chunk_data) + len(new_sent) >= chunk_setting:
                        if len(chunk_data) + len(new_sent) >= chunk_setting + (chunk_setting/5):
                            chunk_count += 1
                            ohtm_file["corpus"][archive][interview]["sent"][str(nr)]["chunk"] = chunk_count
                            chunk_data = new_sent
                        else:
                            ohtm_file["corpus"][archive][interview]["sent"][str(nr)]["chunk"] = chunk_count
                            chunk_data += ohtm_file["corpus"][archive][interview]["sent"][str(nr)]["cleaned"]
                            chunk_count += 1
                            chunk_data = []
                    else:
                        ohtm_file["corpus"][archive][interview]["sent"][str(nr)]["chunk"] = chunk_count
                        chunk_data += new_sent

        ohtm_file["settings"]["preprocessing"].update({"chunk_setting": chunk_setting})
        ohtm_file["settings"]["preprocessing"].update({"chunked": "True"})

        ohtm_file = json.dumps(ohtm_file, ensure_ascii=False)
    else:
        for archive in ohtm_file["corpus"]:
            for interview in ohtm_file["corpus"][archive]:
                for nr in ohtm_file["corpus"][archive][interview]["sent"]:
                    ohtm_file["corpus"][archive][interview]["sent"][str(nr)]["chunk"] = 0
    return ohtm_file
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Of the 47,276 chunks formed, only 0.22 % (104) contain more than 120 tokens; each of them consists of a single sentence that is longer than the threshold and cannot be divided by the function. These chunks have been removed from the graph (`cut = True`). 4.18 % (1,978) of the chunks contain fewer tokens than specified, either because they are the final chunk of a transcript (978) or because the following sentence would have exceeded the threshold (1,000). All other chunks (95.60 %) are of comparable size, so that the topic model is calculated on documents of comparable length. Of these 47,276 chunks, 47,255 entered the model. The 21 chunks that did not enter the model are final chunks of interviews: if the last sentence of an interview alone started a new chunk, this chunk was not passed to the model when the chunks were assembled for training. Since they have no topic weights, they could not be retrieved via the topic search; the assignment of the weights to all other chunks is not affected. In addition, seven chunks in five interviews remained empty, since an empty chunk was created at the beginning of an interview whenever its first sentence alone already exceeded the threshold. These empty chunks entered the model as documents without tokens and do not affect the topic-word distributions.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "figure-chunk-100-*"]
# Set cut = False to see all chunk lengths
cut = True
BREITE = 600   # Bildbreite in Pixeln

from IPython.display import Image, display
if cut:
    datei = "./media/fig_chunks_by_words_length_cut.png"
    titel = "Length of the final chunks (100 tokens after preprocessing), cut above 120 tokens"
else:
    datei = "./media/fig_chunks_by_words_length.png"
    titel = "Length of the final chunks (100 tokens after preprocessing), all values, logarithmic scale"

metadata = {"jdh": {"module": "object", "object": {"type": "image", "source": [titel]}}}
display(Image(datei, width=BREITE), metadata=metadata)
```

<!-- #region citation-manager={"citations": {"6ht5b": [{"id": "20217732/4B9UBXCC", "source": "zotero"}], "zm3yd": [{"id": "20217732/F8HHFWYU", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
It should be noted that an error occurred while creating the final OHTM file. It affected the import of some transcripts and their subdivision into individual sentences. The error originates from the automatic time alignment and results in a large number of sentences being assigned to a single timecode. Consequently, individual sentences extend beyond 100 words, with some reaching a length of up to 3,000 words. The error was only detected after the final model had been calculated. This reflects a central limitation of LDA: the training data of an existing model cannot be corrected retrospectively. A new model would have to be trained, which would change the topics and thus invalidate the labels, thresholds, and samples based on them (cf. <cite id="zm3yd"><a href="#zotero%7C20217732%2FF8HHFWYU">(Gillies et al. 2022)</a></cite>; <cite id="6ht5b"><a href="#zotero%7C20217732%2F4B9UBXCC">(Fang 2023)</a></cite>). The error affects only 0.37 % (6,640 of 1,793,325) of all `raw` sentences. Its effect on the chunks is limited: only ten chunks exceed three times the median raw chunk length of 497 words before preprocessing. Each of them consists of a single erroneous sentence, and they are distributed across four collections. The effect on the model is therefore small. The overlong sentences do, however, distort the visualizations of sentence and chunk length. To keep these visualizations meaningful, sentences exceeding the specified threshold were excluded from the graphs. Nevertheless, to maximize transparency, the graphs are also available in unaltered form. To display them, it is sufficient to set the variable `cut` to `False` in the respective functions.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
#### Group Size: Choosing the Chunk Length
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"yf5cg": [{"id": "20217732/HGJPHBR2", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Since the chunk size determines which words co-occur within a document, it can, in principle, influence the resulting topics. Whether a coherent narrative falls within a single chunk or is divided across several changes the context in which words appear together. Chunk size and the appropriate number of topics are therefore interdependent. As with the preprocessing parameters, there is no single correct chunk length; it has to be determined by evaluating and comparing different settings with regard to the research question. To test the influence of chunk size, a previous study by Bayerschmidt and Möbus compared chunk sizes of 50, 100, and 150 tokens after preprocessing for a model with 80 topics (<cite id="yf5cg"><a href="#zotero%7C20217732%2FHGJPHBR2">(Bayerschmidt and Möbus 2025)</a></cite>, p. 90–92). Most topics remained stable across all chunk sizes, while some merged with other topics or split up depending on the chunk size, and a few occurred in only one of the models. The results did not indicate an optimal chunk size; the topics of each model were internally consistent, so that the choice of chunk size depends on the research interest and use case.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"b9lci": [{"id": "20217732/F8E46RVN", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
This raises the question of whether chunk size has a measurable influence on the topic modeling results at all. One possible reason for the ambiguous findings is that chunk sizes of 50, 100, and 150 tokens are too similar to allow a reliable assessment. In a study comparing chunk lengths ranging from 10 to 1,700 words in 23 steps, Du likewise concludes that evaluating topic models by chunk length does not yield a clear answer (<cite id="b9lci"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>, p. 121f., 195f.). Although the number of incoherent topics increased with chunk length, the most coherent topics were found in models with longer chunks. Changing the chunk size also changes the number of chunks: the smaller the chunks, the more documents the model is based on. Du notes that it is not yet clear whether the differences between the models depend on the size or on the number of chunks, and that further research is needed.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
Since neither the previous study nor Du's study was able to identify an optimal chunk size, the chunk size was chosen according to the task of retrieving text passages for qualitative analysis. A size of 100 tokens after preprocessing, corresponding to roughly 500 words in the original transcript, was selected: passages of this length are short enough to remain thematically focused and manageable, yet long enough not to cut through contextual connections.

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["anchor-chap-preproc-results"] -->
#### Checklist: Results of Preprocessing
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->

All the preprocessing functions presented here and contained in the pipeline represent a significant intervention in the actual texts of the corpus. The corpus used in this study contains a total of 23,659,537 words in its `raw` entries. The text was first lemmatized, and stopwords were then removed. Thereafter, a POS filter was applied that retains only nouns, proper nouns, verbs, adjectives, numerals, and adverbs (see [Table 4](#table-4)), leaving 4,800,101 tokens in total. This means that approximately 80 % of the words were removed, whereas the vocabulary decreased only from around 356,000 to 286,000 distinct words, as mainly frequent function words were removed while rare words such as names, places, or dialect forms remained. This intervention is essential for reducing noise in topic modeling, but the cleaned texts would not be suitable for a qualitative analysis of the topic modeling results. Consequently, the individual sentences in the OHTM file are saved in both variants, once in `raw` and once in `cleaned`, so that the results can always be traced back to the actual source texts.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The following table uses topic 25 ("Genussmittel": coffee, alcohol, and tobacco) to show how the topic words change when lemmatization and the POS filter are omitted, when the stopword list is omitted, and when preprocessing is omitted entirely, i.e., without stopword removal, lemmatization, or POS filter. Without the stopword list, core words such as "trinken" (to drink), "rauchen" (to smoke), and "bier" (beer) remain, but frequent words such as "dann" (then), "auch" (also), "mal" (once), and "da" (there) occupy many of the top ranks. Without any preprocessing, the top 20 words are very similar across all topics, so that no direct correspondence between topics can be established. For this model, the topic shown is therefore the one that can be assigned thematically via the content words among its top 10 words (here "essen" (to eat) and "brot" (bread)) and in which the core words of the final topic receive the highest weights ("kaffee" (coffee) at rank 24).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "table-topic-25-preprocessing-*"] -->
**Table 3: Topic "Genussmittel" in four preprocessing variants (30 highest-weighted words, English translations in parentheses; word overlap with the final topic in brackets)**

| Rank | Final model<br>(topic 25) | Without lemmatization<br>and POS filter [73 %] | Without<br>stopword list [23 %] | Without<br>preprocessing [7 %] |
|---:|---|---|---|---|
| 1 | **trinken** *(drink)* | **kaffee** *(coffee)* | **trinken** *(drink)* | **und** *(and)* |
| 2 | **kaffee** *(coffee)* | **trinken** *(drink)* | **dann** *(then)* | **essen** *(eat)* |
| 3 | **rauchen** *(smoke)* | **bier** *(beer)* | **auch** *(also)* | **ein** *(a)* |
| 4 | **bier** *(beer)* | **getrunken** *(drunk)* | **mal** *(once)* | **die** *(the)* |
| 5 | **flasche** *(bottle)* | **zigaretten** *(cigarettes)* | **da** *(there)* | **das** *(the)* |
| 6 | **wein** *(wine)* | **flasche** *(bottle)* | **rauchen** *(smoke)* | **brot** *(bread)* |
| 7 | **schnaps** *(schnapps)* | **rauchen** *(smoke)* | **bier** *(beer)* | **wir** *(we)* |
| 8 | **glas** *(glass)* | **wein** *(wine)* | **sagen** *(say)* | **es** *(it)* |
| 9 | **zigarett** *(cigarette)* | **schnaps** *(schnapps)* | **gehen** *(go)* | **mit** *(with)* |
| 10 | **tasse** *(cup)* | **glas** *(glass)* | **machen** *(make)* | **sie** *(she/they)* |
| 11 | **tee** *(tea)* | **tee** *(tea)* | **mehr** *(more)* | **war** *(was)* |
| 12 | **alkohol** *(alcohol)* | **geraucht** *(smoked)* | **noch** *(still)* | **eine** *(a)* |
| 13 | **zigarette** *(cigarette)* | **tasse** *(cup)* | **jetzt** *(now)* | **für** *(for)* |
| 14 | **tabak** *(tobacco)* | **alkohol** *(alcohol)* | **kaffee** *(coffee)* | **gab** *(gave)* |
| 15 | **wasser** *(water)* | **tabak** *(tobacco)* | **alkohol** *(alcohol)* | **oder** *(or)* |
| 16 | **tisch** *(table)* | **wasser** *(water)* | **flasche** *(bottle)* | **zu** *(to)* |
| 17 | **kneipe** *(pub)* | **flaschen** *(bottles)* | **aber** *(but)* | **man** *(one)* |
| 18 | **gerne** *(gladly)* | **milch** *(milk)* | **immer** *(always)* | **den** *(the)* |
| 19 | **milch** *(milk)* | **zigarette** *(cigarette)* | **ganz** *(quite)* | **uns** *(us)* |
| 20 | **abends** *(evenings)* | **trinke** *(drink)* | **denn** *(then)* | **einen** *(a)* |
| 21 | **anbieten** *(offer)* | **essen** *(eat)* | **gruppe** *(group)* | **hatten** *(had)* |
| 22 | **lokal** *(pub)* | **gerne** *(gladly)* | **haben** *(have)* | **der** *(the)* |
| 23 | **zucker** *(sugar)* | **kneipe** *(pub)* | **schon** *(already)* | **etwas** *(something)* |
| 24 | **essen** *(eat)* | **trank** *(drank)* | **nehmen** *(take)* | **kaffee** *(coffee)* |
| 25 | **wodka** *(vodka)* | **zucker** *(sugar)* | **einmal** *(once)* | **gegessen** *(eaten)* |
| 26 | **schluck** *(sip)* | **abends** *(evenings)* | **leben** *(live)* | **zum** *(to the)* |
| 27 | **cola** *(cola)* | **trinkt** *(drinks)* | **geben** *(give)* | **alles** *(everything)* |
| 28 | **schön** *(nice)* | **schokolade** *(chocolate)* | **wein** *(wine)* | **dann** *(then)* |
| 29 | **kaufen** *(buy)* | **schön** *(nice)* | **wieder** *(again)* | **kartoffeln** *(potatoes)* |
| 30 | **schmecken** *(taste)* | **tisch** *(table)* | **heute** *(today)* | **haben** *(have)* |
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"5ilhi": [{"id": "20217732/5KWU92SD", "source": "zotero"}], "yb7gk": [{"id": "20217732/5KWU92SD", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
To quantify these differences, each topic of the final model was matched with its best-matching topic in the respective control model on the basis of their 30 highest-weighted words, following the procedure in Möbus et al. (<cite id="5ilhi"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 83, 162); several topics can thus be matched with the same topic. Without lemmatization and the POS filter, the mean overlap is 50.0 % (median 50.0 %), with 54 of the 100 topics reaching at least 50 % and 93 at least 30 %; since the matching compares exact word forms (e.g., "getrunken" instead of "trinken"), this value underestimates the actual similarity. Without the stopword list, the mean overlap is only 29.7 % (median 26.7 %; 13 and 44 topics), as frequent words such as "auch" (also), "da" (there), or "sagen" (to say) pass the POS filter and spread across many topics. Without any preprocessing, it drops to 9.1 % (median 6.7 %), and no topic reaches 30 %. The stopword list thus has the greatest influence on the topics (<cite id="yb7gk"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 36–58).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "anchor-sec-topic57"] -->
The handling of dialect becomes particularly visible in topic 57 (work and steel industry in the GDR). Alongside its top words "eisenhüttenstadt", "eko", and "hochofen" (blast furnace), the topic contains Berlin-Brandenburg dialect forms such as "jemacht" (*gemacht*, done), "jesacht" (*gesagt*, said), "nüscht" (*nichts*, nothing), or "keene" (*keine*, none), which are treated as separate words rather than as variants of their standard forms. Such topics can also be useful for exploration: where metadata are incomplete, they make it possible to identify groups of interviews that share a common place, working context, and way of speaking. In close reading, however, it has to be taken into account that chunks may receive weight for such a topic partly because of their dialect or transcription rather than their subject matter. This problem can be mitigated by the topic mixture of LDA: since each chunk receives a weight for every topic, its thematic content can still be represented by other topics. However, this can only be evaluated meaningfully in combination with close reading.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["anchor-sec-final-tm"] -->
## Starting the Journey: The Final Topic Model
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0qg5b": [{"id": "20217732/F8HHFWYU", "source": "zotero"}], "10sw9": [{"id": "20217732/KXA5UW42", "source": "zotero"}], "ju6yf": [{"id": "20217732/HGJPHBR2", "source": "zotero"}], "lgwwj": [{"id": "20217732/XDEZMGN2", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The final topic model was developed together with Dennis Möbus <cite id="ju6yf"><a href="#zotero%7C20217732%2FHGJPHBR2">(Bayerschmidt and Möbus 2025)</a></cite>. The aim of the modeling was not to create a model specifically for the topic of *Heimat*, but to represent the entire research corpus as comprehensively as possible. When evaluating the models, however, it was already taken into account whether and how narratives of *Heimat* and *Beheimatung* were captured in the topics. Unlike approaches that steer the model toward a particular theme by means of predefined codes or search terms (cf. <cite id="0qg5b"><a href="#zotero%7C20217732%2FF8HHFWYU">(Gillies et al. 2022)</a></cite>, p. 6–9; <cite id="10sw9"><a href="#zotero%7C20217732%2FKXA5UW42">(Alqazlan et al. 2025)</a></cite>), no preconception of how *Beheimatung* is narrated thus enters the computation. The parameters and the final number of topics were determined in the sense of scalable reading <cite id="lgwwj"><a href="#zotero%7C20217732%2FXDEZMGN2">(Krautter 2024)</a></cite> by comparing different models through both distant and close reading and adjusting them in further runs.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"2h1uk": [{"id": "20217732/DSKH8Q69", "source": "zotero"}], "pgzop": [{"id": "20217732/5KWU92SD", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The preprocessing steps and their influence on the results are described in the section on [preprocessing](#anchor-chap-preprocessing) and were analyzed in detail in collaboration with Ina Serif, Tobias Hodel, and Dennis Möbus <cite id="pgzop"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>. The removed stopwords as well as all preprocessing settings and parameters are part of the OHTM file in order to ensure the greatest possible transparency and reproducibility (<cite id="2h1uk"><a href="#zotero%7C20217732%2FDSKH8Q69">(Giménez and Gillings 2026)</a></cite>, p. 50–58).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"9y4r7": [{"id": "20217732/5KWU92SD", "source": "zotero"}], "pz5l2": [{"id": "20217732/5KWU92SD", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
In addition to the number of topics, alpha, the optimization interval, and the number of iterations were specified (see [Table 4](#table-4)). The use of the optimization interval is based on previous work, in which models with an optimization interval produced clearly better results than those without (<cite id="pz5l2"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 149). According to this study, the influence of the optimization interval and the number of iterations on the topics is small (<cite id="9y4r7"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 148); for reasons of stability, the higher values of 500 and 5,000 were nevertheless chosen.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"4n4hx": [{"id": "20217732/R2K98APE", "source": "zotero"}], "c3m2b": [{"id": "20217732/699XM8FV", "source": "zotero"}], "gcx6q": [{"id": "20217732/ZIGUYY9P", "source": "zotero"}], "grmd9": [{"id": "20217732/F8E46RVN", "source": "zotero"}], "nbz9m": [{"id": "20217732/5KWU92SD", "source": "zotero"}], "pcb4p": [{"id": "20217732/QR5LS2Y7", "source": "zotero"}], "t2r1f": [{"id": "20217732/GNGLTXTV", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Since the settings can be chosen freely, they can only be determined on the basis of the quality of the results. To determine the number of topics, common coherence metrics were first tested in previous work (<cite id="nbz9m"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 86–113): `C_NPMI` <cite id="t2r1f"><a href="#zotero%7C20217732%2FGNGLTXTV">(Bouma 2009)</a></cite>, `C_UMass` <cite id="c3m2b"><a href="#zotero%7C20217732%2F699XM8FV">(Mimno et al. 2011)</a></cite>, `C_UCI` <cite id="gcx6q"><a href="#zotero%7C20217732%2FZIGUYY9P">(Newman et al. 2010)</a></cite>, and `C_V` <cite id="4n4hx"><a href="#zotero%7C20217732%2FR2K98APE">(Röder, Both, and Hinneburg 2015)</a></cite>. A coherence measure calculates how often the words of a topic list co-occur in the corpus; a high value indicates a semantic relationship and is intended to reflect the quality of a model (<cite id="grmd9"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>, p. 48f.). Perplexity, another common metric, has already proven unsuitable in practice for identifying better results <cite id="pcb4p"><a href="#zotero%7C20217732%2FQR5LS2Y7">(Chang et al. 2009)</a></cite>. Since all four coherence measures are implemented in Gensim, they could be applied directly to the LDA models. In three experimental setups on three corpora of historical sources (LUSIR, ZRRP, and SMCH), which differ from the research corpus used here, the coherence measures were calculated for different numbers of topics at different intervals: from 50 to 1,000 topics in steps of 50, from 20 to 500 topics in steps of 20, and from 5 to 300 topics in steps of 5. 
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "figure-coherence-*"]
from IPython.display import Image, display
metadata = {
    "jdh": {
        "module": "object",
        "object": {
            "type": "image",
            "source": [
                "Coherence values (C_V, C_NPMI, C_UCI, C_UMass) for different numbers of topics on three corpora (data: Möbus et al. 2026)"
            ]
        }
    }
}
display(Image("./media/coherence_metrics.png", width=600), metadata=metadata)
```

<!-- #region citation-manager={"citations": {"1mk6o": [{"id": "20217732/F8E46RVN", "source": "zotero"}], "nfh0e": [{"id": "20217732/5KWU92SD", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
However, no objective threshold could be derived from these calculations. For `C_V`, qualitatively good models showed values of around 0.45, but when this value was used as a threshold, 20 to 60 models per corpus remained, so that no clear decision was possible. The other three measures decreased continuously with an increasing number of topics, as they average over all topics (<cite id="nfh0e"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 111; <cite id="1mk6o"><a href="#zotero%7C20217732%2FF8E46RVN">(Du 2024)</a></cite>, p. 88).
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"97kzl": [{"id": "20217732/HGJPHBR2", "source": "zotero"}], "ntoan": [{"id": "20217732/DWHZIAEB", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
To determine the number of topics, a minimum of 50 and a maximum of 500 topics were chosen as starting points, and the range was then narrowed down step by step. The models were evaluated and compared on the basis of the topic-word distributions, the topic-document distributions, and exemplary inspections of documents. A further criterion was the distribution of chunks across the topics, which was visualized in a bar chart. The aim was a model with topics of different sizes, since not all themes occur equally often in the corpus. The theme of "family", for example, can be expected across all collections and is correspondingly large, whereas "subcultures", as a marginal phenomenon, tends to be small <cite id="97kzl"><a href="#zotero%7C20217732%2FHGJPHBR2">(Bayerschmidt and Möbus 2025)</a></cite>. This is made possible by the optimization interval, which adjusts alpha individually for each topic and thus also addresses the criticism that LDA "imposes all topics to be of more or less equal size" (<cite id="ntoan"><a href="#zotero%7C20217732%2FDWHZIAEB">(Carlsen and Ralund 2022)</a></cite>, p. 5). In the final model, the optimized alpha values range from 0.0047 to 0.293 (median 0.034). Models with more than 100 topics proved too specific and fragmented large topics, while the 90-topic model lost central topics; the 100-topic model remained the most convincing throughout. Finally, the stability of the final model was tested by comparing it with models calculated with different random seeds and with a control model in which only a single stopword was changed (see [Reproducibility and Stability](#anchor-chap-stability)). The original model with 100 topics was retained.
<!-- #endregion -->

<!-- #region deletable=true editable=true jdh={"module": "object", "object": {"source": ["Settings and Specifications of the used topic model"]}} slideshow={"slide_type": ""} tags=["table-final-model-parameter-*"] -->
**Table 4: Parameters of the final topic model**

| Parameter | Key in OHTM file | Value | Meaning |
|---|---|---|---|
| Topics | `topics` | 100 | Number of topics computed |
| Chunk size | `chunk_setting` | 100 tokens | Length of the chunks after preprocessing; corresponds to roughly 500 words in the original transcript |
| Chunks | – | 47,255 | Number of chunks included in the model (of 47,276 chunks formed from the 991 interviews) |
| Alpha | `alpha` | 5 | Initial value for the distribution of topics within chunks (sum over all topics, i.e., 0.05 per topic; starting value for the automatic optimization in MALLET) |
| Optimization interval | `optimize_interval_mallet` | 500 | Interval (in iterations) at which alpha is re-estimated from the data; allows topics of different sizes |
| Iterations | `iterations_mallet` | 5,000 | Number of passes of the estimation procedure (Gibbs sampling) |
| Random seed | `random_seed_mallet` | 100 | Fixed starting value of the random number generator, ensuring reproducibility |
| Parts of speech | `allowed_postags` | `NOUN, PROPN, VERB, ADJ, NUM, ADV` | Parts of speech retained for modeling: nouns, proper nouns, verbs, adjectives, numerals, and adverbs |
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["anchor-chap-stability"] -->
#### Reproducibility and Stability
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
To test reproducibility, the entire pipeline was re-run from the raw transcripts with identical settings, the same random seed, and the same versions of spaCy and its German language model (3.7.0). The resulting topic distributions for all 47,255 chunks and the topic word lists were identical to those of the final model. Re-running the preprocessing with a later version of the language model (3.8.0), by contrast, changed the lemmatization of 16 % of the sentences and resulted in a model that differed from the original as much as a model computed with a different random seed. Reproducibility thus depends not only on the settings but also on the exact software versions, which are therefore also stored in the settings of the OHTM file.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"9dhuf": [{"id": "20217732/IF7BCK5V", "source": "zotero"}], "evw7k": [{"id": "20217732/5KWU92SD", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Even small changes to the random seed can lead to diverging models (<cite id="9dhuf"><a href="#zotero%7C20217732%2FIF7BCK5V">(Althage 2022)</a></cite>, p. 265; <cite id="evw7k"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 83). The final model was therefore compared with five models with different random seeds (32, 161, 1012, 1337, and 2026), using the same matching procedure as for the [preprocessing variants](#anchor-sec-preprocessing-comparison). Across the five comparisons, the mean overlap ranges from 67.3 to 72.0 % (median 70.0 to 80.0 %); between 82 and 86 of the 100 topics reach an overlap of at least 50 % and between 94 and 97 of at least 30 %. For 48.5 to 53.5 % of the chunks, the topic with the highest weight corresponds to the matched topic in the respective seed model. 
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
A further control model, in which only "Herr" was added to the stopword list ([see above](#anchor-sec-herr-frau)), yields a mean overlap of 67.7 % (median 73.3 %) and thus lies within the range of the seed comparisons: changing a single stopword affects the model about as much as changing the random seed. How these differences affect topics 4, 44, and 85 and the final sample is examined in the [excursus](#anchor-chap-excursus).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
### Topic Training
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The function first reads the individual chunks from the OHTM file by iterating the individual records and forming the chunks based on the records and the matching chunk number. To guarantee the capacity to retrieve the results at a later stage, each segment is assigned an identifier comprising the interview name and the chunk number and is furthermore appended to a list as a tuple. In the context of topic modeling, the transfer of data occurs exclusively for the list of tokens, with the ID excluded. It is evident that the order in which the results and the topic document distribution are output corresponds with the order of the transferred list. Consequently, the results can then be reassembled according to their order. All results, such as topic words, topic document distribution, and the parameters, are then saved in the OHTM-file.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
"""
This function calculates the topic model. The mallet_wrapper is based on the gensim wrapper.
The function was deleted in the Version 10. But the developers allowed to copy the wrapper.
See: https://github.com/piskvorky/gensim/releases/tag/4.0.0

Mallet cant handle spaces in patch strings. That's why I set the os.chdri for this patch with the space, if
the model is saved.
"""
from os import environ
import ohtm_pipeline.ohtm_pipeline.mallet_wrapper.corpora as corpora
from ohtm_pipeline.ohtm_pipeline.mallet_wrapper.ldamallet import LdaMallet
from ohtm_pipeline.ohtm_pipeline.mallet_wrapper.coherencemodel import CoherenceModel
import json
import os
from ohtm_pipeline.ohtm_pipeline.basic_functions.convert_ohtm_file import convert_ohtm_file


def topic_training_mallet(ohtm_file, topics, mallet_path,
                          optimize_interval_mallet: int = 500, iterations_mallet: int = 5000,
                          random_seed_mallet: int = 100, alpha: int = 5,
                          save_model: bool = False, working_folder: str = "",
                          save_name: str = "", save_json: bool = False,
                          ):
    if save_model:
        if save_json:
            if not os.path.exists(os.path.join(working_folder, "Models")):
                os.makedirs(os.path.join(working_folder, "Models"))
            if not os.path.exists(os.path.join(working_folder, "Models", save_name)):
                os.makedirs(os.path.join(working_folder, "Models", save_name))
            os.chdir(os.path.join(working_folder, "Models", save_name))
            prefix_value = save_name + "_"
        else:
            print("You need to set a save_name and set the option save_ohtm_file to True to save the model")
            exit()
    else:
        prefix_value = None

    ohtm_file = convert_ohtm_file(ohtm_file)

    # The single sentences are added together to the preprocessed chunks:
    chunk_data = []
    for a in ohtm_file["corpus"]:
        for i in ohtm_file["corpus"][a]:
            chunk_count = 0
            chunk_text = []
            for n in range(1, (len(ohtm_file["corpus"][a][i]["sent"]) + 1)):
                n = str(n)
                if ohtm_file["corpus"][a][i]["sent"][n]["chunk"] == chunk_count:
                    chunk_text += ohtm_file["corpus"][a][i]["sent"][n]["cleaned"]
                    if n == str((len(ohtm_file["corpus"][a][i]["sent"]))):
                        chunk_data += [[a + "%" + i + " chunk*" + str(chunk_count), chunk_text]]
                else:
                    chunk_data += [[a + "%" + i + " chunk*" + str(chunk_count), chunk_text]]
                    chunk_count += 1
                    chunk_text = []
                    chunk_text += ohtm_file["corpus"][a][i]["sent"][n]["cleaned"]
    print(chunk_data[:10])
    dataset = []
    for i in chunk_data:
        dataset += [i[1]]
    print(dataset[:10])
    print("LDA started")
    id2word = corpora.Dictionary(dataset)
    corpus = [id2word.doc2bow(text) for text in dataset]

    lda_model_mallet = LdaMallet(mallet_path=mallet_path,
                                 corpus=corpus,
                                 id2word=id2word,
                                 num_topics=topics,
                                 alpha=alpha,
                                 iterations=iterations_mallet,
                                 optimize_interval=optimize_interval_mallet,
                                 random_seed=random_seed_mallet,
                                 prefix=prefix_value
                                 )

    if save_model:
        lda_model_mallet.save(os.path.join(working_folder, "Models", save_name, (save_name + "_topic_model")))

    # Converting the results and saving them in the dictionary.
    doc_tops_import = open(lda_model_mallet.fdoctopics(), mode='r', encoding='UTF-8').read()
    doc_tops_mallet = []
    sum_top_weights = 0.0
    top_counter = 0
    min_weight_mallet = 1
    max_weight_mallet = 0
    for line in doc_tops_import.splitlines():
        doc_tops_transfer = []
        for topic_nr, topic in enumerate(line.split()):
            if '.' in topic:
                topic_float = float(topic)
                if topic_float >= 0:  # Threshold for weight
                    sum_top_weights = sum_top_weights + topic_float
                    top_counter += 1
                    doc_tops_transfer.append((topic_nr - 2, topic_float))
                    if topic_float < min_weight_mallet:
                        min_weight_mallet = topic_float
                    if topic_float > max_weight_mallet:
                        max_weight_mallet = topic_float
        doc_tops_mallet.append(doc_tops_transfer)

    average_weight_mallet = sum_top_weights / top_counter

    topwords_mallet = lda_model_mallet.print_topics(num_topics=topics, num_words=1000)

    coherence_model_ldamallet = CoherenceModel(model=lda_model_mallet,
                                               texts=dataset, dictionary=id2word, coherence='c_v')
    coherence_ldamallet = coherence_model_ldamallet.get_coherence()

    # The results are written in the dictionary.
    for i in range(len(doc_tops_mallet)):
        archive = chunk_data[i][0].split("%")[0]
        interview = chunk_data[i][0].split("%")[1].split(" ")[0]
        interview_chunk = chunk_data[i][0].split("*")[1]
        if archive not in ohtm_file["weight"]:
            ohtm_file["weight"][archive] = {}
        if interview not in ohtm_file["weight"][archive]:
            ohtm_file["weight"][archive][interview] = {}
        if interview_chunk not in ohtm_file["weight"][archive][interview]:
            ohtm_file["weight"][archive][interview][interview_chunk] = {}
        for a in doc_tops_mallet[i]:
            ohtm_file["weight"][archive][interview][interview_chunk][a[0]] = a[1]

    # The results from top_words_mallet for every topic are listed as: (0.000*"zetteln" + 0.000*"sozialisten").
    # We have to split the words at "+" and then split the words from the weight to have a tuple (value, word).

    word_list_splitted = []
    for i in topwords_mallet:
        word_list_splitted += [(i[0], i[1].split("+"))]
    for a in word_list_splitted:
        word_weight_splitted = []
        for b in a[1]:
            c = float(b.split("*")[0])
            d = ((b.split("*")[1]).split('"')[1::2])[0]
            word_weight_splitted += [(c, d)]
        ohtm_file["words"][a[0]] = word_weight_splitted

    for archive in ohtm_file["corpus"]:
        for interviews in ohtm_file["corpus"][archive]:
            ohtm_file["corpus"][archive][interviews]["model_base"] = "trained"

    # Saving metadata and variables.
    ohtm_file["settings"]["topic_modeling"].update({"trained": "True"})
    ohtm_file["settings"]["topic_modeling"].update({"model": "mallet"})
    ohtm_file["settings"]["topic_modeling"].update({"topics": topics})
    ohtm_file["settings"]["topic_modeling"].update({"alpha": alpha})
    ohtm_file["settings"]["topic_modeling"].update({"optimize_interval_mallet": optimize_interval_mallet})
    ohtm_file["settings"]["topic_modeling"].update({"iterations_mallet": iterations_mallet})
    ohtm_file["settings"]["topic_modeling"].update({"random_seed_mallet": random_seed_mallet})
    ohtm_file["settings"]["topic_modeling"].update({"coherence": coherence_ldamallet})
    ohtm_file["settings"]["topic_modeling"].update({"average_weight": average_weight_mallet})
    ohtm_file["settings"]["topic_modeling"].update({"min_weight": min_weight_mallet})
    ohtm_file["settings"]["topic_modeling"].update({"max_weight": max_weight_mallet})

    print("Topic modeling and ohtm_file enrichment finished")

    ohtm_file = json.dumps(ohtm_file, ensure_ascii=False)
    return ohtm_file

```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
### Inferring Topics 
<!-- #endregion -->

<!-- #region deletable=true editable=true raw_mimetype="" slideshow={"slide_type": ""} tags=["hermeneutics"] -->
If one wishes to enrich documents or interviews that were not part of the training corpus with the results of a calculated topic model, one may use the inferring function. In this instance, the topics and their respective word distributions, which have been calculated previously, are utilized to determine the topic-document distribution for the new documents. In order to execute this process, it is imperative to consider several factors within the pipeline. Firstly, during the original topic modeling calculation, it is necessary to set the setting save_model to "True". 
Until now, it was not possible to integrate the model itself into the OHTM file, which is why it is stored separately. The MALLET wrapper saves the model as a binary file (.mallet) for the Java application MALLET. Integrating this file into the OHTM file is not straightforward, especially since it must remain possible to import it back into MALLET. To infer new interviews, it is necessary to select the option infer_new_documents in main.py and to choose the OHTM-file of the original model. The pipeline is then used as usual by selecting the folders with the interviews. The decision of whether to save new interviews separately or to integrate them into the original OHTM file is also available to the user. Subsequently, the pipeline loads the new interviews and performs all preprocessing steps based on the saved settings of the original topic model, which is read from the OHTM file. To trace whether an individual interview was part of the model calculation or the enrichment for merged OHTM files, this status is added to the interviews as an entry and supplemented in the settings.

<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
from ohtm_pipeline.ohtm_pipeline.mallet_wrapper.ldamallet import LdaMallet
from ohtm_pipeline.ohtm_pipeline.basic_functions.convert_ohtm_file import convert_ohtm_file
import json
import os



def topic_inferring(ohtm_file,
                    mallet_path: str = "", model_name: str = "", working_folder: str = "",
                    topics: int = 0, iterations_mallet: int = 5000, random_seed_mallet: int = 100):

    # Load the train model and set all necessary variables.
    model_path = os.path.join(working_folder, "Models", model_name, model_name+"_")
    lda_model_mallet = LdaMallet.load(model_path+"topic_model")
    os.chdir(os.path.join(working_folder, "Models", model_name))
    lda_model_mallet.prefix = model_name + "_"
    lda_model_mallet.random_seed = random_seed_mallet

    # The single sentences are added together to the preprocessed chunks:
    ohtm_file = convert_ohtm_file(ohtm_file)

    chunk_data = []
    for a in ohtm_file["corpus"]:
        for i in ohtm_file["corpus"][a]:
            chunk_count = 0
            chunk_text = []
            for n in range(1, (len(ohtm_file["corpus"][a][i]["sent"]) + 1)):
                n = str(n)
                if ohtm_file["corpus"][a][i]["sent"][n]["chunk"] == chunk_count:
                    chunk_text += ohtm_file["corpus"][a][i]["sent"][n]["cleaned"]
                    if n == str((len(ohtm_file["corpus"][a][i]["sent"]))):
                        chunk_data += [[a + "%" + i + " chunk_" + str(chunk_count), chunk_text]]
                else:
                    chunk_data += [[a + "%" + i + " chunk_" + str(chunk_count), chunk_text]]
                    chunk_count += 1
                    chunk_text = []
                    chunk_text += ohtm_file["corpus"][a][i]["sent"][n]["cleaned"]

    dataset = []
    for i in chunk_data:
        dataset += [i[1]]

    print("Starting inferring")

    corpus = [lda_model_mallet.id2word.doc2bow(text) for text in dataset]
    lda_model_mallet[corpus]
    # Converting the results and saving them in the dictionary.
    doc_tops_import = open(lda_model_mallet.fdoctopics() + ".infer", mode='r', encoding='UTF-8').read()

    doc_tops_mallet = []
    sum_top_weights = 0.0
    top_counter = 0
    min_weight_mallet = 1
    max_weight_mallet = 0
    for line in doc_tops_import.splitlines():
        if line.startswith("#doc"):  # The .infer doc has a headline that starts with #doc and has to be skipped
            continue
        doc_tops_transfer = []
        for topic_nr, topic in enumerate(line.split()):
            if '.' in topic:
                topic_float = float(topic)
                if topic_float >= 0:  # Threshold für Weight
                    sum_top_weights = sum_top_weights + topic_float
                    top_counter += 1
                    doc_tops_transfer.append((topic_nr - 2, topic_float))
                    if topic_float < min_weight_mallet:
                        min_weight_mallet = topic_float
                    if topic_float > max_weight_mallet:
                        max_weight_mallet = topic_float
        doc_tops_mallet.append(doc_tops_transfer)

    average_weight_mallet = sum_top_weights / top_counter

    topwords_mallet = lda_model_mallet.print_topics(num_topics=topics, num_words=1000)

    # The results are written in the dictionary.
    for i in range(len(doc_tops_mallet)):
        archive = chunk_data[i][0].split("%")[0]
        interview = chunk_data[i][0].split("%")[1].split(" ")[0]
        interview_chunk = chunk_data[i][0].split("_")[1]
        if archive not in ohtm_file["weight"]:
            ohtm_file["weight"][archive] = {}
        if interview not in ohtm_file["weight"][archive]:
            ohtm_file["weight"][archive][interview] = {}
        if interview_chunk not in ohtm_file["weight"][archive][interview]:
            ohtm_file["weight"][archive][interview][interview_chunk] = {}
        for a in doc_tops_mallet[i]:
            ohtm_file["weight"][archive][interview][interview_chunk][a[0]] = a[1]

    # The results from top_words_mallet for every topic are listed as: (0.000*"zetteln" + 0.000*"sozialisten").
    # We have to split the words at "+" and then split the words from the weight to have a tuple (value, word).
    word_list_splitted = []
    for i in topwords_mallet:
        word_list_splitted += [(i[0], i[1].split("+"))]
    for a in word_list_splitted:
        word_weight_splitted = []
        for b in a[1]:
            c = float(b.split("*")[0])
            d = ((b.split("*")[1]).split('"')[1::2])[0]
            word_weight_splitted += [(c, d)]
        ohtm_file["words"][a[0]] = word_weight_splitted

    for archive in ohtm_file["corpus"]:
        for interviews in ohtm_file["corpus"][archive]:
            ohtm_file["corpus"][archive][interviews]["model_base"] = "inferred"

    # Saving metadata and variables.
    ohtm_file["settings"]["topic_modeling"]["inferred"] = "True"
    ohtm_file["settings"]["topic_modeling"]["trained"] = "True"
    ohtm_file["settings"]["topic_inferred"] = {}
    ohtm_file["settings"]["topic_inferred"]["infer_model"] = model_name
    ohtm_file["settings"]["topic_inferred"].update({"model": "mallet"})
    ohtm_file["settings"]["topic_inferred"].update({"topics": topics})
    ohtm_file["settings"]["topic_inferred"].update({"iterations_mallet": iterations_mallet})
    ohtm_file["settings"]["topic_inferred"].update({"average_weight": average_weight_mallet})
    ohtm_file["settings"]["topic_inferred"].update({"min_weight": min_weight_mallet})
    ohtm_file["settings"]["topic_inferred"].update({"max_weight": max_weight_mallet})

    ohtm_file = json.dumps(ohtm_file, ensure_ascii=False)
    return ohtm_file

```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
A detailed analysis and evaluation of the inference would go beyond the scope of this article, so I would just like to share one observation. For an experiment, I enriched the corpus on which the model was based with the model. The preprocessing remained identical. My assumption was that the enrichment would lead to identical topic-document distributions as in the calculated model. To compare the results, I first added up all the topic values of each individual chunk to obtain the topic distribution for the entire corpus. In the next step, I calculated the percentage deviation of the enriched result from the original result for each topic and plotted it on a line graph. This graph shows that the topic distribution is basically the same, but there are minimal deviations.

<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "figure-inferring-*"]
from IPython.display import Image, display
metadata = {
    "jdh": {
        "module": "object",
        "object": {
            "type": "image",
            "source": [
                "Percentage change in topic weights after inference"
            ]
        }
    }
}
display(Image("./media/inferring.png", width=600), metadata=metadata)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
## Exploring the Results: Topics, Weights, and Chunks
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
Since the evaluation of the models already involved reading the corresponding text passages, the analysis of the final model did not start from scratch: topics related to *Beheimatung* had already been identified during modeling, and further relevant passages had been noted while compiling the corpus. The final model can be analyzed from several perspectives: the interpretation of the topic words, the distribution of topics across the corpus, the topic-document distribution, and the topic distribution within individual chunks.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The save_topic_words function is designed to read the topic words saved in "words" inside the OHTM file and output them as a TXT file. As the words were saved as tuples with an assigned weight, they can be separated to enhance readability.
<!-- #endregion -->

```python editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
def save_topic_words(ohtm_file, working_folder: str = "", save_name: str = "", number_of_words: int = 50):
    ohtm_file = convert_ohtm_file(ohtm_file)
    if ohtm_file["settings"]["topic_modeling"]["trained"] == "True":
        out = open(os.path.join(working_folder, save_name + "_topic_words_" + str(number_of_words)
                                + "_words" + '.txt'), 'w', encoding='UTF-8')
        for top_words in ohtm_file["words"]:
            out_line = []
            for i in range(number_of_words):
                out_line.append((ohtm_file["words"][top_words])[i][1])
            out.write(str(top_words) + " ")
            out.write(str(out_line) + "\n")
            out.write("\n")
        out.close()
    else:
        print("No Topic Model trained")
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
##### Try it out


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The variable “topic” can be used to select different topics from 0 to 99, while “word_number” determines how many words from the topic word list are output. If you set the variable ‘weight’ to “True,” the words are output together with their weighting.
Since these are German terms, an English version of the topic word lists was created using DeepL and added to the OHTM file. The research data contains the first 50 words for each topic, which are always displayed together with the English translation. 
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
# Select the topic and the number of words you want to print:
topic = 5
word_number = 20
# Select weight = True if you want so see the weight per word
weight = False

output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)
if weight: 
    print(ohtm_file["words"][str(topic)][:word_number])
else:
    data_print = []
    word_data = ohtm_file["words"][str(topic)][:word_number]
    for word in word_data:
        data_print.append(word[1])
    print(data_print)

```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Finding "Heimat" in Topics


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The analysis revealed three central topics that correspond to *Heimat* due to their semantic and thematic similarities, as well as the words they contain. Topic 44 is the main topic for the research question, while topics 4 and 85 extend it to the contexts of labor migration and of flight and expulsion.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["table-top-30-words-topic-44-*"] -->
**Table 5: Top 30 words of topic 44 ("Migration und Sprache", migration and language)**

| # | Word (translation) | # | Word (translation) | # | Word (translation) |
|---:|---|---:|---|---:|---|
| 1 | **deutsch** *(German)* | 11 | **familie** *(family)* | 21 | **schule** *(school)* |
| 2 | **polen** *(Poland)* | 12 | **russland** *(Russia)* | 22 | **türke** *(Turkish person)* |
| 3 | **deutschland** *(Germany)* | 13 | **friedland** *(Friedland transit camp)* | 23 | **wohnen** *(to live)* |
| 4 | **polnisch** *(Polish)* | 14 | **türkei** *(Turkey)* | 24 | **richtig** *(correct)* |
| 5 | **sprache** *(language)* | 15 | **stadt** *(city)* | 25 | **kennen** *(to know)* |
| 6 | **russisch** *(Russian)* | 16 | **russe** *(Russian person)* | 26 | **zeit** *(time)* |
| 7 | **pole** *(Polish person)* | 17 | **heimat** *(homeland)* | 27 | **sowjetunion** *(Soviet Union)* |
| 8 | **lernen** *(to learn)* | 18 | **ausländer** *(foreigner)* | 28 | **litauen** *(Lithuania)* |
| 9 | **land** *(country)* | 19 | **türkisch** *(Turkish)* | 29 | **besuchen** *(to visit)* |
| 10 | **deutsche** *(German person)* | 20 | **grenze** *(border)* | 30 | **anfang** *(beginning)* |
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The words of topic 44 can be contextualized within the themes of migration, arrival, and *Heimat*. In addition to the various countries, the words "grenze" (border), "ausländer" (foreigner), and, among the top 50, "staatsbürgerschaft" (citizenship) indicate movements from the countries mentioned to Germany. Several words among the top 50 can be related to narratives of *Beheimatung*: "heimat" (homeland), "lernen" (to learn), "wohnen" (to live), "kennen" (to know [someone]), "anfang" (beginning), "gehören" (to belong), "fühlen" (to feel), "zuhause" (home), "kultur" (culture), "verschieden" (different), and "problem" (problem). Language, both in terms of learning it and of the problems associated with it, also appears to be part of this topic.


<!-- #endregion -->

<!-- #region citation-manager={"citations": {"ddqom": [{"id": "20217732/6KAVA5YG", "source": "zotero"}], "val58": [{"id": "20217732/6KAVA5YG", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
In determining the topics, especially topic 44, Mitzscherlich's broader perspective on *Heimat* and *Beheimatung* proved helpful. She understands *Beheimatung* as a process whose strategies correspond to the three dimensions of the feeling of *Heimat* (<cite id="ddqom"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 187–189), and these can be traced in the word lists. The "sense of control" is reflected, for example, in "sprache" (language), "lernen" (to learn), "schule" (school), "wohnen" (to live), and "staatsbürgerschaft" (citizenship, rank 42), which name central prerequisites for agency: language skills, education, housing, and legal security. The "sense of community" appears in "familie" (family), "kennen" (to know [someone]), and "gehören" (to belong, rank 33), while "ausländer" (foreigner) points to the experience of being denied belonging (<cite id="val58"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 191f.). For the "sense of coherence", "zuhause" (home, rank 39) and "kultur" (culture, rank 40) are the most likely candidates, while "fühlen" (to feel, rank 34) points to the feeling of *Heimat* as such. The dimensions thus help to identify the words and word combinations behind which narratives of *Beheimatung* can be found; what these words mean in an individual passage, however, only becomes apparent through close reading.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["table-top-30-words-topic-85-*"] -->
**Table 6: Top 30 words of topic 85 ("Flucht und Vertreibung", flight and expulsion)**

| # | Word (translation) | # | Word (translation) | # | Word (translation) |
|---:|---|---:|---|---:|---|
| 1 | **flüchtling** *(refugee)* | 11 | **wohnen** *(to live)* | 21 | **schlesien** *(Silesia)* |
| 2 | **ort** *(place)* | 12 | **stadt** *(city)* | 22 | **bad** *(spa town prefix, as in Bad …)* |
| 3 | **leipzig** *(Leipzig)* | 13 | **flucht** *(flight)* | 23 | **mutter** *(mother)* |
| 4 | **berlin** *(Berlin)* | 14 | **bauer** *(farmer)* | 24 | **tag** *(day)* |
| 5 | **dorf** *(village)* | 15 | **sachsen** *(Saxony)* | 25 | **flüchten** *(to flee)* |
| 6 | **dresden** *(Dresden)* | 16 | **kilometer** *(kilometer)* | 26 | **familie** *(family)* |
| 7 | **westen** *(west)* | 17 | **hamburg** *(Hamburg)* | 27 | **ostpreuß** *(East Prussia; lemmatization artifact)* |
| 8 | **heimat** *(homeland)* | 18 | **45** *(1945)* | 28 | **richtung** *(direction)* |
| 9 | **grenze** *(border)* | 19 | **hannover** *(Hanover)* | 29 | **rüber** *(across)* |
| 10 | **thüringen** *(Thuringia)* | 20 | **drüben** *(over there)* | 30 | **woche** *(week)* |
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"lm4ht": [{"id": "20217732/UBAJF6WP", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
In addition to "heimat" (homeland), topic 85 contains words such as "grenze" (border), "flüchtling" (refugee), "flüchten" (to flee), "wohnen" (to live), and, among the top 50, "aufnehmen" (to take in) and "gehören" (to belong), which can be understood in the context of flight and expulsion. The number "45" and "ostpreuß" (East Prussia) point to the end of the Second World War. Even if this is not a classic case of migration, narratives about the loss of the old *Heimat* and the finding of a new one can be expected <cite id="lm4ht"><a href="#zotero%7C20217732%2FUBAJF6WP">(Lehmann 1991)</a></cite>. In further analysis and interpretation, the results must be placed in their historical context.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["table-top-30-words-topic-4-*"] -->
**Table 7: Top 30 words of topic 4 ("Arbeitsmigration", labor migration)**

| # | Word (translation) | # | Word (translation) | # | Word (translation) |
|---:|---|---:|---|---:|---|
| 1 | **hamburg** *(Hamburg)* | 11 | **mitarbeiter** *(employee)* | 21 | **gewohnen** *(to get used to; lemmatization artifact)* |
| 2 | **italienisch** *(Italian)* | 12 | **spät** *(late)* | 22 | **barmbek** *(Barmbek, district of Hamburg)* |
| 3 | **italiener** *(Italian person)* | 13 | **herr** *(Mr./gentleman)* | 23 | **eppendorf** *(Eppendorf, district of Hamburg)* |
| 4 | **italien** *(Italy)* | 14 | **altona** *(Altona, district of Hamburg)* | 24 | **arbeit** *(work)* |
| 5 | **deutsch** *(German)* | 15 | **ausländer** *(foreigner)* | 25 | **bahnhof** *(train station)* |
| 6 | **hamburger** *(of Hamburg)* | 16 | **konsulat** *(consulate)* | 26 | **[name]** *(personal name removed)* |
| 7 | **firma** *(company)* | 17 | **harburg** *(Harburg, district of Hamburg)* | 27 | **organisieren** *(to organize)* |
| 8 | **arbeiter** *(worker)* | 18 | **ausländisch** *(foreign)* | 28 | **ipuf** *(abbreviation)* |
| 9 | **bahn** *(railway)* | 19 | **lübeck** *(Lübeck)* | 29 | **weltkrieg** *(world war)* |
| 10 | **deutschland** *(Germany)* | 20 | **sogenannter** *(so-called)* | 30 | **tätigkeit** *(activity)* |
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"kt5ae": [{"id": "20217732/38BJ66LM", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Topic 4 is characterized by a strong presence of words related to the city of Hamburg, Italy, and work. The word "gastarbeiter" (guest worker, rank 37) suggests that the topic relates to guest workers from Italy who were employed in Hamburg, probably during the period of Italian labor migration to Germany in the 1960s and 1970s <cite id="kt5ae"><a href="#zotero%7C20217732%2F38BJ66LM">(Sala 2007)</a></cite>. Since the interviews were conducted in German, it is plausible that these former guest workers have since remained in Germany. This makes the topic relevant to the research question, even though the word "heimat" (homeland) does not appear among its topic words.


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
This topic mainly represents a collection of the Werkstatt der Erinnerung on "Italiener in Hamburg" (Italians in Hamburg). As with topic 57 and dialect (see [topic 57](#anchor-sec-topic57)), features shared beyond the subject matter shape the topic: here, shared words, the project theme, and place names in the transcripts lead to an entire collection being grouped into a single topic. This is not a contradiction, however, since the aim is not for every topic to represent a cross-collection theme; rather, the model serves to find relevant chunks across collections for qualitative analysis. By combining different topics, further potentially relevant chunks can be retrieved, including chunks in topic 4 and thus within this specific collection. For this reason, the topic was included in the analysis despite its strong link to a single collection and was examined through close reading. Its inclusion also makes it possible to find chunks from other collections that receive a high weight for this topic.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The following table provides an overview of the three selected topics and the distribution of their chunks at or above the threshold across the corpus.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"uz9l6": [{"id": "20217732/NTTCKAGE", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "table-chunk-distribution-*"] -->
**Table 8: Distribution of the chunks at or above the threshold across collections for topics 44, 4, and 85**

| Topic | Threshold | Chunks | Interviews | Collections | Largest collection<br>(share of chunks) | Share of this collection<br>in corpus (interviews) |
|---:|---:|---:|---:|---:|---|---:|
| 44 | 0.1 | 1,153 | 344 | 28 | ZWA (29 %) | 18.2 % |
| 4 | 0.1 | 443 | 84 | 16 | WdE (79 %) | 3.8 % |
| 85 | 0.2 | 317 | 167 | 22 | DVE (22 %) | 6.3 % |

<small>*Note:* As in the OHTM file, the 25 ADG collections are counted individually here, while the other archives are counted as a whole (31 units in total). DVE is the ADG collection of the project "Die volkseigene Erfahrung" on life in the industrial provinces of the GDR <cite id="uz9l6"><a href="#zotero%7C20217732%2FNTTCKAGE">(Niethammer [1985] 2012)</a></cite>.</small>
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The distribution shows that only topic 4 is concentrated in a single archive, while the other two topics are distributed across the corpus. A higher threshold was chosen for topic 85, since exemplary close readings showed that the chunks at a lower threshold dispersed too widely across different themes. The following table shows the distribution of topic 4, which is strongly linked to a single collection, by topic weight.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "table-topic-4-chunks-*"] -->
**Table 9: Chunks of topic 4 by topic weight and share of the Werkstatt der Erinnerung (WdE)**

| Topic weight | Chunks | of which WdE | Share WdE |
|---|---:|---:|---:|
| 0.1–0.2 | 193 | 119 | 62 % |
| 0.2–0.3 | 128 | 114 | 89 % |
| 0.3–0.4 | 68 | 64 | 94 % |
| 0.4–0.5 | 38 | 38 | 100 % |
| ≥ 0.5 | 16 | 16 | 100 % |
| **Total** | **443** | **351** | **79 %** |
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"51xgs": [{"id": "20217732/QR5LS2Y7", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The results show that the chunks with the highest weights come exclusively from the WdE, while at lower topic weights, chunks from other archives are also retrieved. This confirms, first, that topic 4 is a collection-specific topic and, second, that relevant results can nevertheless be found in other archives. It also highlights an important decision in the research process: up to which weight are chunks considered relevant to the research question? Particularly in light of the criticism that a high topic weight does not guarantee that the interpreted theme is actually present in a given chunk <cite id="51xgs"><a href="#zotero%7C20217732%2FQR5LS2Y7">(Chang et al. 2009)</a></cite>, this decision must be made through a structured procedure.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
Having identified the topics relevant to the research question, the next step is to examine how these topics are distributed across the corpus, which is visualized in a [bar chart](#figure-bargraph-*).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Visualizing the corpus’ topics 


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The bar chart provides a comprehensive overview of the topic distribution across the entire corpus, as well as an analysis of the distribution within the individual archives. The legend can be used to select or deselect individual archives and thus display the topic distribution in individual archives. A more detailed examination of the distribution of the individual archives reveals that Topic 4 is the most prominent within the Werkstatt der Erinnerung archive. The preceding assumption appears to be valid: Topic 4 pertains to the subjects of the interviews in the "Italiener in Hamburg" collection of the Werkstatt der Erinnerung. However, there are also hits in the ADG archive. Topic 85 is strongest within the ADG archive but can also be found in the ZWA archive. The subject of Topic 44 is distributed across the MFL, ADG and ZWA archives, and, to a lesser extent, in WdE. In accordance with the assumption previously outlined, it is evident that this subject is by far the most dominant topic in the MFL archive. However, the overall distribution indicates that the topic is also present in other archives.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["figure-bargraph-*"]
output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)
from ohtm_pipeline.ohtm_pipeline.topic_evaluation.bar_graph import bar_graph_corpus
bar_graph_corpus(ohtm_file)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The bar chart is calculated on the basis of the topic-document distribution of the individual chunks. To do this, the entries in `weight` are iterated, and an entry containing the topic values for each interview is created for each archive. For each interview, the values for each topic per chunk are aggregated and divided by the total number of chunks in the interview. The calculation of the mean value is a method of preventing an overrepresentation of long interviews. The total values of the interviews are then added together and assigned to the individual archives. In this way, not only the overall distribution of the topics across the corpus can be visualized, but also the individual archives thanks to the hierarchy of archive and interview created in the OHTM file. This is possible using the built-in function of the Plotly Express library. A nested dictionary is created for this purpose, with the respective archive as a key and the number of the respective topic as a further key with the weighting as an entry. The dictionary is then converted into a pandas DataFrame and passed to Plotly Express. The bars are displayed as the sum of the individual archives using different colors. In addition, individual archives can be hidden or shown via the legend.

<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
import pandas as pd
import plotly_express as px
from ohtm_pipeline.ohtm_pipeline.basic_functions.convert_ohtm_file import convert_ohtm_file


def bar_graph_corpus(ohtm_file, show_fig: bool = True, return_fig: bool = False):
    ohtm_file = convert_ohtm_file(ohtm_file)
    if ohtm_file["settings"]["topic_modeling"]["trained"] == "True":
        interview_dic = {}
        for archive in ohtm_file["weight"]:
            if archive not in interview_dic:
                interview_dic[archive] = {}
            for interview in ohtm_file["weight"][archive]:
                interview_dic[archive][interview] = {}
                count = 0
                for chunk in ohtm_file["weight"][archive][interview]:
                    count += 1
                    for t in ohtm_file["weight"][archive][interview][chunk]:
                        if t not in interview_dic[archive][interview]:
                            interview_dic[archive][interview].update({t: ohtm_file["weight"][archive][interview][chunk][t]})
                        else:
                            interview_dic[archive][interview].update(
                                {t: interview_dic[archive][interview][t] + ohtm_file["weight"][archive][interview][chunk][t]})
                for entry in interview_dic[archive][interview]:
                     interview_dic[archive][interview].update({entry:interview_dic[archive][interview][entry] / count})

        bar_dic = {}
        for archive in interview_dic:
            bar_dic[archive] = {}
            count = 0
            for interview in interview_dic[archive]:
                count += 1
                for t in interview_dic[archive][interview]:
                    if t not in bar_dic[archive]:
                        bar_dic[archive].update({t: interview_dic[archive][interview][t]})
                    else:
                        bar_dic[archive].update({t: bar_dic[archive][t] + interview_dic[archive][interview][t]})
            for entry in bar_dic[archive]:
                bar_dic[archive].update({entry: bar_dic[archive][entry]})

        df = pd.DataFrame.from_dict(bar_dic)
        df.index = pd.to_numeric(df.index)
        fig = px.bar(df, color_discrete_sequence=px.colors.qualitative.G10)
        fig.update_layout(margin=dict(l=20, r=20, t=20, b=20))
        if show_fig:
            fig.show()
        if return_fig:
            return fig
    else:
        print("No Topic Model trained")
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Visualizing the Interviews' Topics



<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The corpus heatmap provides an overview of the distribution of the individual topics across all interviews in the corpus. It should be noted, however, that this representation does not correspond to the topic-document distribution of the individual chunks but to the average topic-document distribution per interview. The notable clusters indicate interviews that belong to the same collection.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Users can select individual areas or enlarge them using the mouse. The interviews have been numbered consecutively and are arranged in this order along the y-axis.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["figure-heatmap-corpus-ohtm-*"]
archive = "all" #you can filter the heatmap to show single archives just replace "all" with the archive abbreviation "zwa", "adg" etc. 
z_score = True

output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)
from ohtm_pipeline.ohtm_pipeline.topic_evaluation.heatmaps import heatmap_corpus
heatmap_corpus(ohtm_file, option_selected = archive, z_score = z_score)
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The average values of the heat map are calculated according to the same principle as the bar chart. The chunks of an interview are then added together with their values and divided by the number of chunks in order to avoid an overrepresentation of longer interviews. The values of all interviews are then added to a nested dictionary. In this dictionary, each interview is a key, and the individual topics are also keys, with the corresponding weights as entries. The dictionary is converted into a Pandas DataFrame and then passed to Plotly_Express. The Plotly-Express library used allows the user to zoom in and select individual areas. This is a significant advantage, because the heatmap rapidly becomes more convoluted as the corpus expands. It is therefore possible to filter the heatmap according to the individual archives.
The color intensity of the individual cells is contingent on their respective values; the darker the color, the greater the weight of the topics. The ratio of the color values to each other is based on the largest and smallest values. Large values have a significant impact on the heatmap, causing the other values to appear paler. This results in a more indistinct display of the distribution of individual topics. The data set was homogenized by calculating a z-score, the standard deviation of the individual values with `z = (x - mean) / std`, to obtain a better overview. The objective of this procedure is not to achieve statistical comparability, but rather to enhance the clarity of the graphical representation. Through z-score normalization, the ratios between the individual values remain preserved. This adjustment serves to minimize the influence of extreme values, thereby ensuring the reliability and validity of the data. However, in order to maintain transparency, the respective calculation can be displayed by setting the variable z-score to "True" or "False".

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
It is interesting to see that the thematic similarities between interviews conducted within the same research project are reflected in the assignment of the same topics. This is particularly evident for topic 4, which dominates in the interviews of a single research project, whereas topic 44 is distributed across many collections (see [Table 8](#table-chunk-distribution-*).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Finding "Beheimatung" inside the Chunks


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The topic-document distribution is used to trace topic 44 back to the individual chunks in order to gain initial insights into the actual content of the text passages. This is an important part of the analysis, as it is here that the quantitative and qualitative evaluation are combined. To begin with, the chunks in which topic 44 has been assigned the highest weight are examined closely.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
To do this, the option `search_for_topics_in_chunks` must be set to `True` in `main.py`, and the variable `topic_search` must be set to the number of the topic being searched for, in this case 44. The variable `chunk_weight` specifies the threshold at or above which the topic weight of a chunk must lie in order for it to be displayed.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)
from ohtm_pipeline.ohtm_pipeline.topic_evaluation.topics_prints import print_chunk_with_weight_search
topic = 44
threshold  = 0.5

print_chunk_with_weight_search(ohtm_file=ohtm_file, topic_search = topic, chunk_weight=threshold )
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The first five results refer to four different interviews from three different archives: MFL20006, MFL10150, ADG0620, MFL20006, and WdE0460. The following explanations focus on the first, third, and fifth results in order to cover three different interviews from three different archives. For better readability, the German chunk texts are quoted in English translation.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
# Function to print the chunk 23 of the interview mfl20006
output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)
from ohtm_pipeline.ohtm_pipeline.topic_evaluation.topics_prints import print_chunk

print_chunk(ohtm_file, interview_id = "mfl20006", chunk_number = 23)
```

<!-- #region citation-manager={"citations": {"1nxte": [{"id": "20217732/3HZ6JKFA", "source": "zotero"}], "ge06i": [{"id": "20217732/6KAVA5YG", "source": "zotero"}], "wq198": [{"id": "20217732/3HZ6JKFA", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
With a topic weight of 0.599, chunk 23 of the interview MFL20006 (<cite id="1nxte"><a href="#zotero%7C20217732%2F3HZ6JKFA">(M. and M. 2021)</a></cite>, p. 39–41) has the highest weight for topic 44 in the entire corpus. The three different speaker abbreviations in the transcript show that it is a joint interview with two interviewees. In total, three different themes can be identified in this passage, all of which relate to *Heimat* and *Beheimatung*. First, the two talk about their difficulties with the German language and their experiences of rejection or disdain, which they attribute to their language skills and the first impression these made on others. It is notable that they are asked directly about their impression of Germany, which shapes the following answer. One of the interviewees states that he now feels at home in Germany and that it "[is] the best thing that could happen to us. We are really very, very happy" (<cite id="wq198"><a href="#zotero%7C20217732%2F3HZ6JKFA">(M. and M. 2021)</a></cite>, p. 40). He also uses the Bavarian dialect form "dahoam" (*daheim*, at home) once. The chunk was not found through this word but through its surrounding vocabulary on language and arrival; the dialect word only becomes visible in close reading (see the [note on "dahoam"](#anchor-sec-dahoam)). The use of a dialect word already shows a certain form of local rootedness, as the local language usage has been appropriated. This self-perception is, however, somewhat qualified by the subsequent statements, in which they speak of experiences of rejection by some Germans. Nevertheless, they do not attribute these experiences to nationality as such but to the attitudes of individuals. In terms of Mitzscherlich's dimensions, the passage can be related to the "sense of control" (language skills) and the "sense of community" (rejection and recognition by others) (<cite id="ge06i"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 187–189).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "anchor-sec-dahoam"] -->
A closer analysis shows that "dahoam" was included in the calculation, but because it occurs rarely in the corpus, it does not appear among the topic words of topic 44. The high topic weight therefore results mainly from the other words of the passage, such as "deutsch" (German), "russisch" (Russian), "lernen" (to learn), "land" (country), "ausländer" (foreigner), or "wohnen" (to live). As shown in the section on [preprocessing](#anchor-chap-preprocessing) and in the example of [topic 57](#anchor-sec-topic57), dialect forms are not normalized but treated as separate words. The extent to which narratives that do not contain the term *Heimat* were found via the topic weights is discussed in more detail in the [excursus](#anchor-chap-excursus).
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
# Function to print the chunk 3 of the interview adg0620
output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)
from ohtm_pipeline.ohtm_pipeline.topic_evaluation.topics_prints import print_chunk

print_chunk(ohtm_file, interview_id = "adg0620", chunk_number = 3)
```

<!-- #region citation-manager={"citations": {"c763s": [{"id": "20217732/6KAVA5YG", "source": "zotero"}], "kpu4w": [{"id": "20217732/GEN9HSET", "source": "zotero"}], "nkzgx": [{"id": "20217732/GEN9HSET", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Chunk 3 of the interview ADG0620 (<cite id="nkzgx"><a href="#zotero%7C20217732%2FGEN9HSET">(Familie A. 1981)</a></cite>, p. 3f.) has the third-highest weight for topic 44. The interviewee reports a lack of acceptance and friendliness and the experience of feeling foreign in Germany. According to the interviewee, she was born in Yugoslavia and is Albanian but describes herself as "Mohammedan". She lived in Turkey before arriving in Germany, and although she was a foreigner there, she reports greater acceptance, as she found a connection through religion rather than nationality. The passage gives a good insight into a feeling of home that seems to be missing because she feels foreign: she does not feel perceived "as normal citizens" (<cite id="kpu4w"><a href="#zotero%7C20217732%2FGEN9HSET">(Familie A. 1981)</a></cite>, p. 4).
In terms of Mitzscherlich's dimensions, the passage points to a lacking "sense of community" in Germany, while in Turkey, shared religion seems to have provided a "sense of coherence" (<cite id="c763s"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 187–189).
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""}
# Function to print the chunk 33 of the interview wde0460
output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)
from ohtm_pipeline.ohtm_pipeline.topic_evaluation.topics_prints import print_chunk

print_chunk(ohtm_file, interview_id = "wde0460", chunk_number = 33)
```

<!-- #region citation-manager={"citations": {"m4rvj": [{"id": "20217732/48CHG28V", "source": "zotero"}], "qr66k": [{"id": "20217732/48CHG28V", "source": "zotero"}], "t4bum": [{"id": "20217732/6KAVA5YG", "source": "zotero"}], "vc8vg": [{"id": "20217732/48CHG28V", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
Chunk 33 of the interview WdE0460 (<cite id="m4rvj"><a href="#zotero%7C20217732%2F48CHG28V">(J. and J. 1993)</a></cite>, Timecode: Tape 2 – 00:11:09.13–00:14:02.01) provides another interesting insight, as the interviewee explains that although she has received a German passport, she still sees herself as Polish and not as German. For her, the passport is something purely formal and practical that allows her to move around Europe. At the beginning, she talks about the problems she had with traveling before she had the German passport, as she was repeatedly stopped at border controls. She also expresses surprise at the GDR border guard's remark that she had the wrong passport, and yet she was apparently registered as a "heimatlose Ausländerin" (a legal status for displaced foreigners). After stating that she sees herself as Polish, she remarks defensively that "maybe that sounds bad" (<cite id="qr66k"><a href="#zotero%7C20217732%2F48CHG28V">(J. and J. 1993)</a></cite>, Timecode: Tape 2 – 0:13:29). She quotes her daughter, almost as a counterexample to her own self-image, who speaks Polish but would not describe herself as Polish: "'No, I'm not Polish, but I speak Polish'" (<cite id="vc8vg"><a href="#zotero%7C20217732%2F48CHG28V">(J. and J. 1993)</a></cite>, Timecode: Tape 2 – 0:13:51). She then adds that, according to the teachers, her children also speak perfect German. In terms of Mitzscherlich's dimensions, the passport strengthens the "sense of control" through legal security and mobility, but does not by itself create a sense of belonging in the sense of the "sense of community" (<cite id="t4bum"><a href="#zotero%7C20217732%2F6KAVA5YG">(Mitzscherlich 2019)</a></cite>, p. 187–189). The different themes of this chunk are also reflected in its distribution of other topics. These are the four most important topics of the chunk:
<!-- #endregion -->

<!-- #region deletable=true editable=true jdh={"module": "object", "object": {"source": ["First 25 words of the top four topics of chunk 33 interview WDE0460 "]}} slideshow={"slide_type": ""} tags=["table-chunk-33-interview-wde0460-*"] -->
**Table 10: The four topics with the highest weight in chunk 33 of interview WdE0460 (top 20 words; topic 89: top 25 words)**

| Topic | Weight | Top words |
|---:|---:|:---|
| 44 | 0.529 | deutsch (German), polen (Poland), deutschland (Germany), polnisch (Polish), sprache (language), russisch (Russian), pole (Polish person), lernen (to learn), land (country), deutsche (German person), familie (family), russland (Russia), friedland (Friedland transit camp), türkei (Turkey), stadt (city), russe (Russian person), heimat (homeland), ausländer (foreigner), türkisch (Turkish), grenze (border) |
| 50 | 0.109 | zeit (time), arbeit (work), gerne (gladly), richtig (correct / right), schön (nice / beautiful), beruf (profession), problem (problem), schwer (difficult), versuchen (to try), schaffen (to manage), schlecht (bad), geld (money), anfang (beginning), tag (day), stelle (position / job), möglichkeit (possibility / opportunity), merken (to notice), helfen (to help), letzter (last), übernehmen (to take over) |
| 63 | 0.090 | kind (child), tochter (daughter), heiraten (to marry), sohn (son), gebären (to give birth), verheiraten (to marry off), familie (family), mädchen (girl), zweiter (second), wohnen (to live), schön (beautiful / nice), mutter (mother), wohnung (apartment), haus (house), enkel (grandchild), kennen (to know [someone]), sterben (to die), eltern (parents), spät (late), lernen (to learn) |
| 89 | 0.090 | papier (paper), schicken (to send), tag (day), unterschreiben (to sign), melden (to report / to register), post (mail), wussen (to know; lemmatization artifact), telefon (telephone), adresse (address), spät (late), antrag (application), anrufen (to call), ausweis (ID card), unterlage (document / record), polizei (police), dokument (document), rot (red), liste (list), zeigen (to show), entlassen (to release / to dismiss), rufen (to call / to shout), pass (passport), warten (to wait), nummer (number), büro (office) |

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
In addition to topic 44, through which this chunk was found, topic 50 describes work and challenges, with the words "problem" (problem), "schwer" (difficult), "versuchen" (to try), "schaffen" (to manage), and "schlecht" (bad). Topic 63 is about family, and topic 89 describes various forms of bureaucracy. All of these topics can be found in the text of the chunk. It is interesting that topic 44 has by far the greatest weight, while the other three topics are more or less equally distributed.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The advantage of the OHTM file structure is that identical interview keys can be used to call up related results at several levels. To find the chunks whose topic weight lies at or above the desired threshold, the levels archive, interview, and chunk in `weight` are iterated. If the value lies at or above the threshold, the keys can be used directly to call up the entries in `corpus`. There, the individual sentences of the interview are iterated, and the `raw` entries of the sentences whose chunk number matches are combined in chronological order. At the same time, the speaker abbreviation is added once and only changed for sentences with a different speaker. The combined text is then output in the console. The time codes of the first and the last sentence of the chunk are stored in a further variable in order to specify the exact time of the chunk.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
def print_chunk_with_weight_search(ohtm_file, topic_search: int = 0, chunk_weight: float = 0.3, show_links: bool = False):
    ohtm_file = convert_ohtm_file(ohtm_file)
    anonymized_status = False
    if ohtm_file["settings"]["topic_modeling"]["trained"] == "True":
        sent_final = []
        link_tape = "1"
        for archive in ohtm_file["weight"]:
            for interview in ohtm_file["weight"][archive]:
                try:
                    if ohtm_file["corpus"][archive][interview]["anonymized"] == "True":
                        anonymized_status = True
                except KeyError:
                    anonymized_status = False
                for chunks in ohtm_file["weight"][archive][interview]:
                    chunk_start_marker = 0
                    speaker = "None"
                    if str(ohtm_file["weight"][archive][interview][chunks][str(topic_search)]) >= str(chunk_weight):
                        if "e" in str(ohtm_file["weight"][archive][interview][chunks][str(topic_search)]):
                            next
                        else:
                            sent_current = []
                            for number in ohtm_file["corpus"][archive][interview]["sent"]:
                                int_sent = copy.deepcopy(ohtm_file["corpus"][archive][interview]["sent"][number]["chunk"])
                                if int(int_sent) == int(chunks):
                                    chunk_start_marker += 1
                                    if chunk_start_marker == 1:  # to mark the beginning of the chunk for the first timecode
                                        if ohtm_file["corpus"][archive][interview]["sent"][number]["time"] != {}:
                                            timcodes_available = True
                                            chunk_start_time = \
                                            ohtm_file["corpus"][archive][interview]["sent"][number]["time"]
                                            link_tape = \
                                            ohtm_file["corpus"][archive][interview]["sent"][number]["tape"]
                                        else:
                                            timcodes_available = False
                                            link_tape = "1"
                                            chunk_start_time = "False"
                                    if ohtm_file["corpus"][archive][interview]["sent"][number]["speaker"] == {}:
                                        sent_current.append(str(ohtm_file["corpus"][archive][interview]["sent"][number]["raw"]) + " ")
                                        chunk_end_time = \
                                        ohtm_file["corpus"][archive][interview]["sent"][number]["time"]
                                    else:
                                        if speaker == ohtm_file["corpus"][archive][interview]["sent"][number]["speaker"]:
                                            sent_current.append(str(
                                                ohtm_file["corpus"][archive][interview]["sent"][number]["raw"]) + " ")
                                            chunk_end_time = \
                                                ohtm_file["corpus"][archive][interview]["sent"][number]["time"]
                                        else:
                                            sent_current.append(str("*" +
                                                ohtm_file["corpus"][archive][interview]["sent"][number]["speaker"]) + ":* ")
                                            sent_current.append(str(
                                                ohtm_file["corpus"][archive][interview]["sent"][number]["raw"]) + " ")
                                            speaker = ohtm_file["corpus"][archive][interview]["sent"][number]["speaker"]
                                            chunk_end_time = \
                                                ohtm_file["corpus"][archive][interview]["sent"][number]["time"]
                            sent_current = " ".join(sent_current)
                            sent_current_2 = (str(ohtm_file["weight"][archive][interview][chunks][str(topic_search)]),
                                              interview, chunks, sent_current, chunk_start_time, chunk_end_time,
                                              timcodes_available, link_tape, archive, anonymized_status
                                              )
                            sent_final.append(sent_current_2)
        print("\n" + "The Topic Nr. " + str(topic_search) + " above " + str(chunk_weight)
              + " was found in this chunks:")
        print("weight | interview-id | chunk | raw-text")
        sent_final.sort(reverse = True)
        for interview in sent_final:
            if interview[-1]:
                if interview[-4]:
                    link = create_link(interview[-2].lower(), interview[1].lower(), interview[4], interview[7])
                    print(interview[0] + " | " + interview[1] + " | " + interview[2] + " | " + interview[4] + "–"
                          + str(interview[5]) + " | " + "This interview is anonymized and can be found: " + link)
                else:
                    link = create_link(interview[-2].lower(), interview[1].lower(), interview[4], interview[7])
                    print(interview[0] + " | " + interview[1] + " | " + interview[2] + " | " + "no timecodes" + " | "
                          + "This interview is anonymized and can be found: " + link)
            else:
                if interview[-4]:
                    print(interview[0] + " | " + interview[1] + " | " + interview[2] + " | " + interview[4] + "–"
                          + str(interview[5]) + " | " + interview[3])
                else:
                    print(interview[0] + " | " + interview[1] + " | " + interview[2] + " | " + "no timecodes" + " | "
                          + interview[3])
                if show_links:
                    link = create_link(interview[-2].lower(), interview[1].lower(), interview[4], interview[7])
                    print(link)
        print("\n")
        print("To view one chunk in a better presentation,"
              " print the chunk you want directly with 'print_interview_chunk'.")
    else:
        print("No Topic Model trained")
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Wrong Turns: When Topic Weights Mislead
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
As noted at several points above, evaluating chunks solely on the basis of their topic weights is not sufficient. The following example illustrates how the statistically calculated topic and the researcher's interpretation can diverge. With a weight of 0.43 for topic 44, chunk 2 of the interview WdE0459 ranks 23rd among the 36 chunks in the corpus with a weight above 0.4 and would thus, at first glance, be a suitable candidate for qualitative analysis. Close reading, however, reveals that the words in this interview passage convey content other than what the interpretation of the topic suggests.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"1ki2b": [{"id": "20217732/3U382FK7", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["chunk-wde0459", "quote-wde0459-*"] -->
> *__Int:__ And I would be interested in how, before 1939, so before the war, the relationship was between people of Polish nationality and German nationality who lived together in Poland, what the relationship between them was like.*<br>
> *__Mr. C.:__ Well, honestly, in our area, eh, in the vicinity, eh, there were none. But maybe, I don't know, 8, 12 kilometers away, eh, eh, there was a village that was built especially for the Germans.*<br>
> *__Int:__ Mhm.*<br>
> *__Mr. C.:__ Especially. And there were only Germans there. Uh, living there, you know. Later, over time, they emigrated back, back to, to eh, to Germany. […]*<br>
> *__Mr. C.:__ Oh I see, oh and that one was German: So the big, big landowners, estate owners.*<br>
> *__Int:__ Mhm.*<br>
> *__Mr. C.:__ That nearby belonged to the bishop. The Polish bishop. But on one side was a German owner, on the other side was a German owner, they had big eh, big …*<br>
> <cite id="1ki2b"><a href="#zotero%7C20217732%2F3U382FK7">(C. 1992)</a></cite>
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The chunk recounts the relations between Poles and Germans before 1939 in Mr. C.'s place of origin, followed by his time as a prisoner of war. The words "deutsch" (German), "polen" (Poland), "polnisch" (Polish), "deutschland" (Germany), and "sprache" (language) are likely to have caused the high weight. In terms of content, however, it is not a narrative of *Beheimatung*, since it does not recount arriving in or belonging to a new place but rather life together before migration. This finding shows that qualitative analysis must be an integral part of the research process.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Diving Deeper – Further Insights into the Results


<!-- #endregion -->

<!-- #region citation-manager={"citations": {"klbsc": [{"id": "20217732/5KWU92SD", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The interview chronology heatmap <cite id="klbsc"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite> shows the topic weights of the chunks of a single interview in chronological order, so that sequences and changes of topics within an interview become visible.

<!-- #endregion -->

<!-- #region citation-manager={"citations": {"4wnus": [{"id": "20217732/KD9I7NCG", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
In addition to the functions used and presented here, the pipeline offers further options for analyzing the results. If the variable `search_for_topics_in_interview` is set to `True`, the chunk search does not take place within the entire corpus but only within a single interview, which is specified via `interview_id`. The `print_interview_chunk` function can be used to access and output specific chunks from interviews. In addition to the other search options for the chunks, the interview chronology heatmap provides a visual representation of the distribution of topics within an individual interview. Developed by Dennis Möbus <cite id="4wnus"><a href="#zotero%7C20217732%2FKD9I7NCG">(Möbus 2025)</a></cite>, it transfers the corpus heatmap to the level of the individual interview, but with one significant change. Swapping the x- and y-axes allows the chronological sequence of the interview to be shown in the graph. The x-axis shows the individual chunks in chronological order, while the y-axis shows the topics. This places the topics and their weights in the temporal sequence of the interview. This makes it possible to relate the individual chunks to each other in sequence. For example, are there longer passages (i.e., several consecutive chunks) with the same topic distribution, indicating a longer coherent passage in terms of content? Or are there interesting changes in topic that become visible through the sequence of two chunks and their corresponding topic weights? The interview chronology heatmap can be displayed by specifying the desired interview via the `interview_id` variable and setting `show_heatmap_interview` to `True`.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["figure-interview-heatmap-*"]
output_folder: str = (r"./media")
load_file_name = "jdh_ohtm_pipeline_final_version"
ohtm_file = load_json_function(load_file_name, output_folder)
from ohtm_pipeline.ohtm_pipeline.topic_evaluation.heatmaps import heatmap_interview
heatmap_interview(ohtm_file, interview_id="mfl20006")
```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The figure above shows the chronological heatmap of interview MFL20006. At first glance, it is clear that topic 44 runs throughout the interview and plays a significant part in the narrative. Between chunks 14 and 20, however, it appears less significant. When topic 44 appears in the MFL interviews, the topic word list must be taken into account, as topic 44 refers not only to migration and *Heimat* but also, in particular, to Friedland. Instead, other topics come to the fore in this section: in chunks 14 to 16, in which the interviewees describe their arrival in Friedland and their time there, topics 15 (travel) and 86 (daily routines) show high weights, followed by topic 77 (living) as they describe finding an apartment, and topic 50 (work and challenges) as they talk about looking for work. The sequence of topics thus reflects the sequence of the narrative.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The interview chronology heatmap function creates a nested dictionary from the individual interview chunks, where the chunks act as the keys for a dictionary in which topics and their corresponding values are assigned to entries. This dictionary is then converted into a pandas DataFrame and passed to Plotly Express. Unlike the corpus heatmap, the interview chronology heatmap shows the raw topic weights of the chunks without standardization. Plotly Express allows users to zoom in and select individual areas.
<!-- #endregion -->

```python deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"]
from builtins import print
import pandas as pd
import plotly_express as px
from ohtm_pipeline.ohtm_pipeline.basic_functions.convert_ohtm_file import convert_ohtm_file


def heatmap_corpus(ohtm_file, option_selected: str = "all",
                   show_fig: bool = True, return_fig: bool = False, z_score: bool = True):

    ohtm_file = convert_ohtm_file(ohtm_file)

    if ohtm_file["settings"]["topic_modeling"]["trained"] == "True":
        if option_selected == "all":
            heat_dic = {}
            for archive in ohtm_file["weight"]:
                for interview in ohtm_file["weight"][archive]:
                    heat_dic[interview] = {}
                    count = 0
                    for c in ohtm_file["weight"][archive][interview]:
                        count += 1
                        for t in ohtm_file["weight"][archive][interview][c]:
                            if t not in heat_dic[interview]:
                                heat_dic[interview].update({t: ohtm_file["weight"][archive][interview][c][t]})
                            else:
                                heat_dic[interview].update(
                                    {t: heat_dic[interview][t] + ohtm_file["weight"][archive][interview][c][t]})
                    for entry in heat_dic[interview]:
                        heat_dic[interview].update({entry: heat_dic[interview][entry] / count})
            df = pd.DataFrame.from_dict(heat_dic)
        else:
            archive = option_selected
            heat_dic = {}
            for interview in ohtm_file["weight"][archive]:
                heat_dic[interview] = {}
                count = 0
                for c in ohtm_file["weight"][archive][interview]:
                    count += 1
                    for t in ohtm_file["weight"][archive][interview][c]:
                        if t not in heat_dic[interview]:
                            heat_dic[interview].update({t: ohtm_file["weight"][archive][interview][c][t]})
                        else:
                            heat_dic[interview].update(
                                {t: heat_dic[interview][t] + ohtm_file["weight"][archive][interview][c][t]})
                for entry in heat_dic[interview]:
                    heat_dic[interview].update({entry: heat_dic[interview][entry] / count})

            df = pd.DataFrame.from_dict(heat_dic)
        if z_score:
            mean = df.mean()
            std_dev = df.std()
            z_scores = ((df - mean) / std_dev)
            df = z_scores
        df = df.transpose()
        fig = px.imshow(df, color_continuous_scale='dense', aspect='auto')
        fig.update_traces(hovertemplate="Interview: %{y}" "<br>Topic: %{x}" "<br>Weight: %{z}<extra></extra>")
        fig.update_layout(clickmode='event+select')
        fig.update_layout(clickmode='event+select')
        fig.update(layout_coloraxis_showscale=False)
        fig.update_layout(margin=dict(l=20, r=20, t=20, b=20))
        if show_fig:
            fig.show()
        if return_fig:
            return fig
    else:
        print("No Topic Model trained")

```

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Boundaries of Visual Exploration
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The visual explorations of the topic modeling results presented in this chapter are a useful way of obtaining initial results on the distributions and thus on the themes. The bar chart of the topic distribution provides an overview of the distribution across the entire corpus and, through the subdivision of the bars, across the individual archives. The corpus heatmap shows how the topics are distributed on average across the individual interviews and where groups of similar themes, or of similar transcription practices (see [Preprocessing Results](#anchor-chap-preproc-results)), may be found. The interview heatmap provides insight into the chronological sequence within an interview and shows how the transitions between individual chunks unfold and which chunks belong together in this sequence. These visual approaches work well for exploration. However, because of the limitations of LDA, the associated uncertainty, and the lack of any guarantee that the topic weights reflect the interpreted themes, they only allow for approximations and initial analyses. To answer a research question, a final sample for qualitative analysis has to be compiled from the chunks themselves. This selection has to be based on the topic-document weights and the determination of a threshold. The threshold, however, cannot simply be derived from the highest-weighted results either. It has to be set in a systematic and iterative process that alternates between distant and close reading: the threshold is gradually lowered, and exemplary readings of the interview passages are used to determine whether the expected narratives can still be found. All chunks at or above the threshold are then combined into a "chunk sample". Because of the remaining uncertainty, this chunk sample is reviewed for content, filtered according to the research interest, and then analyzed.


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
This step-by-step and iterative procedure, not only in modeling but also in determining the final sample, corresponds in essential respects to the methodology of grounded theory, in particular to theoretical sampling. The combination of the two methods, topic modeling and grounded theory, is the subject of the dissertation.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
### Marking a Location: How Passages with Low Topic Weights Can Be Missed
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
The marker passages from the preliminary study served as fixed points against which the topic weights of a model could be checked. The following chunk is one of them. With a weight of 0.161 for topic 44 ("Migration und Sprache", migration and language), it would not have been retrieved at a threshold of 0.2, although it contains a narrative of *Beheimatung*. Marker passages such as this one thus helped to determine how far the threshold had to be lowered, as described above.

<!-- #endregion -->

<!-- #region citation-manager={"citations": {"0vg02": [{"id": "20217732/3ZA7A2Y9", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["quote-adg2250-*"] -->
> *__Int:__ Have you ever had any trouble with the Italian language at any point in your life?*<br>
> *__Mr. L.:__ I was talking with my sister—talking and talking and talking—and then I switched from Italian to German, I didn’t even notice—my sister just looked at me, let me keep talking—and then she said to me, “Yeah,” she said, “great. (Laughter) Now you can tell me all over again—I have no idea what you were saying,” and then it clicked for me that you automatically switch from your native language.*<br>
> *__Int:__ So German is actually your native language, too?*<br>
> *__Mr. L.:__ Basically, look, I've been doing this since '61—that's 38 years.*<br>
> <cite id="0vg02"><a href="#zotero%7C20217732%2F3ZA7A2Y9">(F. 1999)</a></cite>
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
Asked whether he has ever had trouble with the Italian language, the interviewee recounts how, in conversations with his sister, he switches into German without noticing, whereupon she asks him to say it again. The word "Heimat" does not occur; nevertheless, the passage points to *Beheimatung* through language, which is hardly reflected in the topic words and only becomes visible in close reading.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "anchor-chap-excursus"] -->
### Excursus – What Has Arrived: Evaluating the Sample
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
This section anticipates the content analysis of the topic model regarding *Heimat* and *Beheimatung* carried out in the dissertation in order to show the possibilities and limitations of the method. By setting the thresholds for topic 44 (0.1), topic 4 (0.1), and topic 85 (0.2), a chunk sample of 1,875 chunks from 477 interviews in 30 different collections was compiled. After content review, the final sample comprised 355 chunks from 112 interviews in 24 collections. The precision of the chunk sample, i.e., the share of chunks that proved relevant in close reading, is thus 18.9 %. To assess whether lowering the thresholds was worthwhile, the following table shows, using topic 44 as an example, how many chunks in each weight range ended up in the final sample.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "table-chunks-topic-weight-topic-44-*"] -->
**Table 11: Share of the chunks of topic 44 in the final sample by topic weight**

| Weight topic 44 | Chunk sample | of which in final sample | Share |
|---|---:|---:|---:|
| 0.1–0.15 | 501 | 60 | 12.0 % |
| 0.15–0.2 | 286 | 62 | 21.7 % |
| 0.2–0.3 | 250 | 97 | 38.8 % |
| 0.3–0.4 | 80 | 43 | 53.8 % |
| > 0.4 | 36 | 27 | 75.0 % |
| **Total** | **1,153** | **289** | **25.1 %** |
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The table also shows that even the low weight range (0.1–0.15) contributes 60 chunks to the final sample, albeit with a share of only 12 % relevant chunks.


<!-- #endregion -->

<!-- #region citation-manager={"citations": {"hyxd4": [{"id": "20217732/FIHCUQL9", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
For verification, the results were compared with the 187 interviews that had been marked as migration interviews on the basis of collection and interview metadata as well as information on places of birth and residence (<cite id="hyxd4"><a href="#zotero%7C20217732%2FFIHCUQL9">(Bayerschmidt 2026)</a></cite>). The marking was not used to select the chunks but only for the subsequent evaluation.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "table-marked-interviews-*"] -->
**Table 12: Interviews marked as migration interviews by metadata in the corpus, the chunk sample, and the final sample**

| | Marked | Share of all<br>marked (187) | Unmarked | Total | Share of<br>marked |
|---|---:|---:|---:|---:|---:|
| ***Interviews*** | | | | | |
| Corpus | 187 | 100.0 % | 804 | 991 | 18.9 % |
| Chunk sample | 149 | 79.7 % | 328 | 477 | 31.2 % |
| Final sample | 74 | 39.6 % | 38 | 112 | 66.1 % |
| ***Chunks*** | | | | | |
| Final sample | 299 | – | 56 | 355 | 84.2 % |
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Of the 1,875 chunks in the chunk sample, 355 contained a narrative of *Beheimatung* after close reading. The share of marked interviews rises from 18.9 % in the corpus to 31.2 % in the chunk sample and 66.1 % in the final sample, and 84.2 % of the relevant chunks come from marked interviews. This supports the plausibility of the procedure, but it is also to be expected, since the selected topics themselves reflect migration. At the same time, 56 relevant chunks come from 38 unmarked interviews in 15 collections, which would not have been found via the metadata. Conversely, 113 marked interviews are not represented in the final sample. Whether they contain narratives of *Beheimatung* elsewhere was not examined, since only the suggested chunks were read. The values are therefore only an approximation of recall.


<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Since terms such as *Heimat* or *Heimweh* occurred in several chunks, it was also examined whether a keyword search would have led to similar results. The search included *Heimat* (homeland) with all compounds and derivatives such as *Heimatort* (hometown) or *heimatlich* (of one's homeland), *Heimweh* (homesickness), *Zuhause* or *zu Hause* (home, at home), *daheim* (at home), and *heimisch* (native, feeling at home) (see the following table).
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "table-search-term-*"] -->
**Table 13: Chunks containing at least one search term in the corpus, the chunk sample, and the final sample**

| | Chunks | Chunks with<br>search term | Share |
|---|---:|---:|---:|
| Corpus (all chunks formed) | 47,276 | 9,072 | 19.2 % |
| Chunk sample | 1,875 | 446 | 23.8 % |
| Final sample | 355 | 148 | 41.7 % |
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
Only 148 of the 355 relevant chunks (41.7 %) contain one of these terms; 207 would not have been found via a keyword search. In the corpus, the terms occur in 9,072 chunks from 953 of the 991 interviews, i.e., in almost five times as many chunks as the chunk sample contains. A keyword search would thus hardly narrow down the material while missing the larger part of the narratives in the final sample. No general statement for the entire corpus can be derived from this, however, since only the chunks of the chunk sample were read.
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"tneng": [{"id": "20217732/FLVTFWBS", "source": "zotero"}], "u6dhp": [{"id": "20217732/5KWU92SD", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics"] -->
The comparison with a keyword search shows what the procedure finds in contrast to an alternative search strategy. A further question is to what extent the selection depends on the particular model. To test this, the final sample was compared with six control models: five models with different random seeds and the model with "Herr" as an additional stopword. In each control model, the topics corresponding to topics 4, 44, and 85 were identified by matching each topic of the final model with its best-matching topic in the control model on the basis of their 30 highest-weighted words (<cite id="u6dhp"><a href="#zotero%7C20217732%2F5KWU92SD">(Möbus et al. 2026)</a></cite>, para. 83, 162), and the same thresholds were applied (see the following table). Across the control models, 37.7 to 78.9 % of the 355 chunks in the final sample were retrieved via the corresponding topics; if topics that split into two parts are taken into account, the share rises to 59.2 to 84.8 %. Between 77 and 96 of the 112 interviews remained represented. The collections that drop out are those represented by no more than three chunks in the final sample. Topic 44 in particular is divided differently depending on the model, so that the share retrieved depends strongly on whether all parts are taken into account. Topic 85, by contrast, could hardly be reproduced in any control model: at most 12 of its 45 chunks were retrieved. In the model with "Herr" as a stopword, the chunk boundaries shift slightly, so that this comparison is only approximate. The comparison thus shows that topic modeling does not provide complete coverage of all relevant interview passages but rather a model-dependent yet traceable selection of what is read (<cite id="tneng"><a href="#zotero%7C20217732%2FFLVTFWBS">(Baumer et al. 2017)</a></cite>, p. 1407). For grounded theory, this is not a fundamental shortcoming, since it aims not at completeness but at theoretical saturation.
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} tags=["hermeneutics", "table-terieval-final-sample-*"] -->
**Table 14: Retrieval of the final sample (355 chunks) in the control models**

| Control model | Word overlap<br>(topic 4 / 44 / 85) | Final sample<br>retrieved | Interviews<br>(of 112) | Collections<br>(of 24) |
|---|:---:|---:|---:|---:|
| Seed 32 | 23 / 63 / 37 % | 291 (82.0 %) | 91 | 20 |
| Seed 161 | 83 / 53 / 33 % | 301 (84.8 %) | 86 | 18 |
| Seed 1012 | 73 / 57 / 30 % | 282 (79.4 %) | 86 | 20 |
| Seed 1337 | 73 / 47 / 30 % | 210 (59.2 %) | 77 | 18 |
| Seed 2026 | 77 / 53 / 63 % | 299 (84.2 %) | 96 | 20 |
| "Herr" as stopword | 60 / 57 / 33 % | 285 (80.3 %) | 89 | 19 |
| **Range** | | **59.2–84.8 %** | **77–96** | **18–20** |

<small>*Note:* Word overlap of the best-matching topic based on the 30 highest-weighted words. Chunks retrieved via the corresponding topics, including topics that split into two parts.</small>
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
## Arriving: Conclusion
<!-- #endregion -->

<!-- #region citation-manager={"citations": {"tkx59": [{"id": "20217732/FIHCUQL9", "source": "zotero"}], "y0ft7": [{"id": "20217732/7A3EGPZ7", "source": "zotero"}]}} deletable=true editable=true slideshow={"slide_type": ""} -->
The OHTM-Pipeline presented in this article provides an integrated working environment for applying topic modeling to life history interviews. It makes it possible to import the interviews, set the necessary parameters, compute a model, explore the results in various content-related and visual ways, and output all of this in a single file, the OHTM file. The pipeline is openly accessible and designed to have a low entry barrier: after installing Python, Java, and MALLET, users only need to specify directories and switch individual options on or off; no programming skills are required. Although it is designed for the CSV and ODT formats of Oral-History.Digital, it can also be used with plain TXT files. If speaker labels are to be retained, the files must first be brought into the intended structure.

In principle, the OHTM-Pipeline and the associated OHTM file enable a transparent publication of the research data together with all relevant parameters, results, and stopword lists. In practice, however, such an open publication is only possible to a limited extent because of data protection regulations and the archives' terms of use. A reduced OHTM file without transcripts offers a good compromise: via its interview IDs, which serve as pseudonyms, and the timecodes, the results can be traced back to the interviews by anyone with access to the archives.

The proof of concept on *Beheimatung* shows that a largely unexplored corpus can be examined exploratively by means of the topic distribution and that relevant chunks can be found via the topic weights. At the same time, it became clear that topic modeling alone is not sufficient. A high topic weight indicates shared vocabulary, but not whether a chunk actually contains a narrative of *Beheimatung*. The suggested chunks must therefore be verified through close reading. In the further analysis, 1,875 chunks were selected via the thresholds, of which 355 from 112 interviews in 24 collections proved relevant in close reading; 207 of these contain none of the search terms (see [Excursus](#anchor-chap-excursus); <cite id="tkx59"><a href="#zotero%7C20217732%2FFIHCUQL9">(Bayerschmidt 2026)</a></cite>). The comparison with control models showed that a different model would have led to a partly different selection; topic modeling thus provides a model-dependent yet traceable selection rather than complete coverage ([see Table 14](#table-14)). Since the iterative procedure in modeling, threshold setting, and sample compilation corresponds in essential respects to grounded theory, which aims at theoretical saturation rather than completeness, the two methods can be combined well.

Initial results suggest that *Beheimatung* can succeed even in the face of experienced rejection; a detailed analysis follows in the dissertation.

Using the insights gained in the creation and initial analysis of the final model, further evaluations will be carried out. These will include examining combinations of other topics with topics 44, 4, and 85 and verifying the findings through close reading. The analysis of chunk 33 of interview WdE0460 revealed an intersection between topic 44 and topic 89, which corresponds to the concept of bureaucracy. This finding can now be investigated further by searching for correlations between these two topics and for combinations with other topics in the respective chunks in order to learn more about the connections between *Heimat* and bureaucracy.

It will be examined to what extent these connections differ between the individual collections and the various forms of migration, mobility, and arrival, and whether similarities or differences emerge. These correlations can then be explained by drawing on their historical context. Here, too, it must be borne in mind that the correlations are determined via the topic weights, which do not guarantee that the interpreted theme is actually present in the second or third topic of a chunk. Close reading therefore remains necessary at this stage as well.

However, the approach has shown that the actual analysis process, the mutual combination of the various levels of results, loses its dynamic character and becomes static, since for each step values such as topic numbers, interview IDs, or chunk numbers have to be changed manually in a prepared script and the script has to be run again. For this reason, an interactive dashboard based on the functions of the OHTM-Pipeline has been developed, which uses the OHTM file as input and links the various levels of results iteratively, so that the analysis can move directly between corpus, interview, and chunk (<cite id="y0ft7"><a href="#zotero%7C20217732%2F7A3EGPZ7">(Bayerschmidt 2026a)</a></cite>). A desirable next step would be to implement the entire pipeline as standalone software with a graphical user interface that covers not only analysis but also import, preprocessing, and modeling, and that does not require the separate installation of Python, Java, and MALLET.

Beyond *Beheimatung*, the pipeline can also be applied to other research questions, since the model is not tailored to a specific theme but represents the entire corpus. Moreover, the data structure of the OHTM file is not tied to LDA. Since each sentence remains linked to its interview, speaker, and timecode, the data can also be combined with other methods, such as locally run language models or vector-based approaches. Finally, the architecture already provides for the integration of interview metadata, such as year of birth, gender, or origin. In the future, this would allow topic distributions to be compared according to such characteristics, provided that the metadata are available for the respective collections.

<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
## Bibliography
<!-- #endregion -->

<!-- #region deletable=true editable=true slideshow={"slide_type": ""} -->
<!-- BIBLIOGRAPHY START -->
<div class="csl-bib-body">
  <div class="csl-entry"><i id="zotero|20217732/K9PXZS6X"></i>Aletras, Nikolaos, and Mark Stevenson. 2013. “Evaluating Topic Coherence Using Distributional Semantics.” In <i>Proceedings of the 10th International Conference on Computational Semantics (IWCS 2013) – Long Papers</i>, edited by Alexander Koller and Katrin Erk, 13–22. Potsdam, Germany: Association for Computational Linguistics. <a href="https://aclanthology.org/W13-0102/">https://aclanthology.org/W13-0102/</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/KXA5UW42"></i>Alqazlan, Lama, Zheng Fang, Michael Castelle, and Rob Procter. 2025. “A Novel, Human-in-the-Loop Computational Grounded Theory Framework for Big Social Data.” <i>Big Data &#38; Society</i> 12 (2): 20539517251347598. <a href="https://doi.org/10.1177/20539517251347598">https://doi.org/10.1177/20539517251347598</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/IF7BCK5V"></i>Althage, Melanie. 2022. “Potenziale und Grenzen der Topic- Modellierung mit Latent Dirichlet Allocation für die Digital History.” In <i>Digital History</i>, edited by Karoline Dominika Döring, Stefan Haas, Mareike König, and Jörg Wettlaufer, 255–78. De Gruyter. <a href="https://doi.org/10.1515/9783110757101-014">https://doi.org/10.1515/9783110757101-014</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/PQR4BQMA"></i>Angelov, Dimo. 2020. “Top2Vec: Distributed Representations of Topics.” arXiv. <a href="https://doi.org/10.48550/arXiv.2008.09470">https://doi.org/10.48550/arXiv.2008.09470</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/DE2YXMYR"></i>Aysel, Asligül. 2018. <i>Vom “Gastarbeiter” zum “Deutschtürken”? Studien zum Wandel türkischer Lebenswelten in Duisburg</i>. <a href="https://doi.org/10.5771/9783956504310">https://doi.org/10.5771/9783956504310</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/W3YEPUTB"></i>B., Helena. 2005. zwa253Transkript. Interview-Archiv „Zwangsarbeit 1939-1945“. <a href="https://archiv.zwangsarbeit-archiv.de/de/interviews/za253">https://archiv.zwangsarbeit-archiv.de/de/interviews/za253</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/FLVTFWBS"></i>Baumer, Eric P. S., David Mimno, Shion Guha, Emily Quan, and Geri K. Gay. 2017. “Comparing Grounded Theory and Topic Modeling: Extreme Divergence or Unlikely Convergence?” <i>Journal of the Association for Information Science and Technology</i> 68 (6): 1397–1410. <a href="https://doi.org/10.1002/asi.23786">https://doi.org/10.1002/asi.23786</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/ZBUIZSJ7"></i>Bayerschmidt, Philipp. 2025. “Ohtm_pipeline.” Python. Python. <a href="https://github.com/bayerschphi/ohtm_pipeline">https://github.com/bayerschphi/ohtm_pipeline</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/FIHCUQL9"></i>———. 2026a. “Zwischen Ankommen und Herkunft. Beheimatungsprozesse in lebensgeschichtlichen Erzählungen – eine archivübergreifende Sekundäranalyse.” <i>BIOS – Zeitschrift für Biographieforschung, Oral History und Lebensverlaufsanalysen</i>.</div>
  <div class="csl-entry"><i id="zotero|20217732/7A3EGPZ7"></i>———. 2026b. “OHTM-Dashboard. Interaktives visuelles Topic-Modeling-Analyse-Tool.” <i>Zeitschrift für digitale Geisteswissenschaften</i> 11 (July). <a href="https://doi.org/10.17175/2026_009">https://doi.org/10.17175/2026_009</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/HGJPHBR2"></i>Bayerschmidt, Philipp, and Dennis Möbus. 2025. “Leben gelabelt. Inhaltsverzeichnisse für Sammlungen lebensgeschichtlicher Interviews computergestützt erstellen.” <i>BIOS – Zeitschrift für Biographieforschung, Oral History und Lebensverlaufsanalysen</i>.</div>
  <div class="csl-entry"><i id="zotero|20217732/CBXIFRVG"></i>Binder, Beate. 2008. “Heimat als Begriff der Gegenwartsanalyse? Gefühle der Zugehörigkeit und soziale Imaginationen in der Auseinandersetzung um Einwanderung.” <i>Zeitschrift für Volkskunde</i> 104 (1): 1–17.</div>
  <div class="csl-entry"><i id="zotero|20217732/JMYGNNQL"></i>Blanke, Tobias, Michael Bryant, and Mark Hedges. 2020. “Understanding Memories of the Holocaust—A New Approach to Neural Networks in the Digital Humanities.” <i>Digital Scholarship in the Humanities</i> 35 (1): 17–33. <a href="https://doi.org/10.1093/llc/fqy082">https://doi.org/10.1093/llc/fqy082</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/NGJ3HCW2"></i>Blei, David, Andrew Ng, and Michael Jordan. 2003. “Latent Dirichlet Allocation.” <i>Journal of Machine Learning Research</i>, Journal of Machine Learning Research 3, 3: 993–1022.</div>
  <div class="csl-entry"><i id="zotero|20217732/GNGLTXTV"></i>Bouma, Gerlof. 2009. “Normalized (Pointwise) Mutual Information in Collocation Extraction.” <i>Proceedings of the Biennial GSCL Conference 2009</i>, January.</div>
  <div class="csl-entry"><i id="zotero|20217732/GP9Q4XV3"></i>Boyd, Douglas A., and Mary A. Larson. 2014. <i>Oral History and Digital Humanities: Voice, Access, and Engagement</i>. New York: Palgrave Macmillan. <a href="http://ebookcentral.proquest.com/lib/fuhagen-ebooks/detail.action?docID=1953056">http://ebookcentral.proquest.com/lib/fuhagen-ebooks/detail.action?docID=1953056</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/2J6TXA2M"></i>Brown, Madeline, and Paul Shackel. 2023. “Text Mining Oral Histories in Historical Archaeology.” <i>International Journal of Historical Archaeology</i> 27 (3): 865–81. <a href="https://doi.org/10.1007/s10761-022-00680-5">https://doi.org/10.1007/s10761-022-00680-5</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/H66J89G4"></i>Burns, Patrick J. 2018. “Constructing Stoplists for Historical Languages.” <i>Digital Classics Online</i>, December, 4–20. <a href="https://doi.org/10.11588/dco.2018.2.52124">https://doi.org/10.11588/dco.2018.2.52124</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/LWB5MSJA"></i>Byrne, William, David Doermann, Martin Franz, Samuel Gustman, Jan Hajič, Douglas Oard, Michael Picheny, et al. 2004. “Automatic Recognition of Spontaneous Speech for Access to Multilingual Oral History Archives.” <i>IEEE Transactions on Speech and Audio Processing</i> 12 (January): 420–35.</div>
  <div class="csl-entry"><i id="zotero|20217732/3U382FK7"></i>C., Julius. 1992. FZH/WdE 459. Werkstatt der Erinnerung (WdE).</div>
  <div class="csl-entry"><i id="zotero|20217732/DWHZIAEB"></i>Carlsen, Hjalmar Bang, and Snorre Ralund. 2022. “Computational Grounded Theory Revisited: From Computer-Led to Computer-Assisted Text Analysis.” <i>Big Data &#38; Society</i>. <a href="https://journals.sagepub.com/doi/full/10.1177/20539517221080146">https://journals.sagepub.com/doi/full/10.1177/20539517221080146</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/QR5LS2Y7"></i>Chang, Jonathan, Sean Gerrish, Chong Wang, Jordan Boyd-graber, and David Blei. 2009. “Reading Tea Leaves: How Humans Interpret Topic Models.” In <i>Advances in Neural Information Processing Systems</i>. Vol. 22. Curran Associates, Inc. <a href="https://proceedings.neurips.cc/paper_files/paper/2009/hash/f92586a25bb3145facd64ab20fd554ff-Abstract.html">https://proceedings.neurips.cc/paper_files/paper/2009/hash/f92586a25bb3145facd64ab20fd554ff-Abstract.html</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/3HA5LPF7"></i>Cherukuri, Komala Subramanyam, Pranav Abishai Moses, Aisa Sakata, Jiangping Chen, and Haihua Chen. 2025. “Large Language Models for Oral History Understanding with Text Classification and Sentiment Analysis.” arXiv. <a href="https://doi.org/10.48550/arXiv.2508.06729">https://doi.org/10.48550/arXiv.2508.06729</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/AP8GLR7B"></i>Churchill, Rob, and Lisa Singh. 2022. “The Evolution of Topic Modeling.” <i>ACM Computing Surveys</i> 54 (10s): 215:1-215:35. <a href="https://doi.org/10.1145/3507900">https://doi.org/10.1145/3507900</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/6HBPL7EY"></i>Demantowsky, Marko. 2021. “Was soll das bloß mit dieser ‘Heimat’?” In <i>Geschichtsbewusstsein in der Gesellschaft. Festschrift für Bernd Schönemann zum 65. Geburtstag</i>, 170–88. Frankfurt am Main: Wochenschau Verlag. <a href="https://doi.org/10.17613/csawb-13m84">https://doi.org/10.17613/csawb-13m84</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/XHYM5GXH"></i>D’Ignazio, Catherine, and Lauren F. Klein. 2020. <i>Data Feminism</i>. Strong Ideas. Cambridge, MA, USA: MIT Press. <a href="https://mitpress.mit.edu/9780262044004/data-feminism/">https://mitpress.mit.edu/9780262044004/data-feminism/</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/D3KBRXUR"></i>Dobson, James. 2020. “Interpretable Outputs: Criteria for Machine Learning in the Humanities.” <i>Digital Humanities Quarterly</i> 15 (2).</div>
  <div class="csl-entry"><i id="zotero|20217732/F8E46RVN"></i>Du, Keli. 2024. “Understanding LDA Topic Modeling: An Evaluation from the Perspective of Digital Humanities.” PhD thesis, Universität Würzburg. <a href="https://doi.org/10.25972/OPUS-34826">https://doi.org/10.25972/OPUS-34826</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/3ZA7A2Y9"></i>F., Luigi. 1999. adg2250. Archiv „Deutsches Gedächtnis“. Forschungsdatenzentrum des Instituts für Geschichte und Biographie.</div>
  <div class="csl-entry"><i id="zotero|20217732/GEN9HSET"></i>Familie A. 1981. adg0620 Interview by Michael Zimmermann. Archiv Deutsches Gedächtnis. <a href="https://deutsches-gedaechtnis.fernuni-hagen.de">https://deutsches-gedaechtnis.fernuni-hagen.de</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/4B9UBXCC"></i>Fang, Zheng. 2023. “Topic Modelling for Computational Grounded Theory.” Phd, University of Warwick. <a href="http://webcat.warwick.ac.uk/record=b3988512">http://webcat.warwick.ac.uk/record=b3988512</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/4GB3GBXX"></i>Franken, Lina. 2026. “Computationelle Samplingstrategien in der Grounded Theory. Große Mengen Text nachnutzbar machen.” In <i>Praxis Grounded Theory: Theoriegenerierendes empirisches Forschen in medienbezogenen Lebenswelten. Ein Lehr- und Arbeitsbuch</i>, edited by Christian Pentzold, Andreas Bischof, and Nele Heise, 399–413. Wiesbaden: Springer Fachmedien. <a href="https://doi.org/10.1007/978-3-658-49157-4_20">https://doi.org/10.1007/978-3-658-49157-4_20</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/EKKVRCCE"></i>Gerstenberg, Annette, and Cord Pagenstecher. 2022. “‘Mi ricordo’, ‘je me souviens’: ich erinnere mich. Sammlungsübergreifende Interviewanalysen in Oral History und Korpuslinguistik.” <i>apropos [Perspektiven auf die Romania]</i>, no. 9 (December): 213–39. <a href="https://doi.org/10.15460/apropos.9.1902">https://doi.org/10.15460/apropos.9.1902</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/F8HHFWYU"></i>Gillies, Marco, Dhiraj Murthy, Harry Brenton, and Rapheal Olaniyan. 2022. “Theme and Topic: How Qualitative Research and Topic Modeling Can Be Brought Together.” arXiv. <a href="https://doi.org/10.48550/arXiv.2210.00707">https://doi.org/10.48550/arXiv.2210.00707</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/DSKH8Q69"></i>Giménez, Diego, and Mathew Gillings. 2026. “Topic Modeling in the Digital Humanities: On Replicability and Transparency.” <i>Digital Humanities Quarterly</i> 20 (July). <a href="https://doi.org/10.63744/fd8kvzfesr2y">https://doi.org/10.63744/fd8kvzfesr2y</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/8AIV92KZ"></i>Glaser, Barney, and Anselm Strauss. 1967. <i>The Discovery of Grounded Theory: Strategies for Qualitative Research</i>. Chicago: Aldine.</div>
  <div class="csl-entry"><i id="zotero|20217732/FSLMX35I"></i>Griffiths, Thomas, and Mark Steyvers. 2004. “Finding Scientific Topics.” <i>Proceedings of the National Academy of Sciences</i> 101 (April): 5228–35. <a href="https://doi.org/10.1073/pnas.0307752101">https://doi.org/10.1073/pnas.0307752101</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/Q25E4MUY"></i>Grootendorst, Maarten. 2022. “BERTopic: Neural Topic Modeling with a Class-Based TF-IDF Procedure.” arXiv. <a href="https://doi.org/10.48550/arXiv.2203.05794">https://doi.org/10.48550/arXiv.2203.05794</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/PWDTM7BC"></i>Hiltmann, Torsten. 2022. “Vom Medienwandel zum Methodenwandel: Die fortschreitende Digitalisierung und ihre Konsequenzen für die Geschichtswissenschaften in historischer Perspektive.” In <i>Digital History</i>, edited by Karoline Dominika Döring, Stefan Haas, Mareike König, and Jörg Wettlaufer, 13–44. De Gruyter. <a href="https://doi.org/10.1515/9783110757101-002">https://doi.org/10.1515/9783110757101-002</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/CQ6D4YB5"></i>Hodel, Tobias, Dennis Möbus, and Ina Serif. 2022. “Von Inferenzen und Differenzen. Ein Vergleich von Topic-Modeling-Engines auf Grundlage historischer Korpora.” <i>Von Menschen und Maschinen: Mensch-Maschine-Interaktionen in digitalen Kulturen</i>, 185–209. <a href="https://doi.org/10.57813/20220623-153139-0">https://doi.org/10.57813/20220623-153139-0</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/BKIAIJ6N"></i>Hoffman, Matthew, Francis Bach, and David Blei. 2010. “Online Learning for Latent Dirichlet Allocation.” In <i>Advances in Neural Information Processing Systems</i>. Vol. 23. Curran Associates, Inc. <a href="https://papers.nips.cc/paper_files/paper/2010/hash/71f6278d140af599e06ad9bf1ba03cb0-Abstract.html">https://papers.nips.cc/paper_files/paper/2010/hash/71f6278d140af599e06ad9bf1ba03cb0-Abstract.html</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/JP3U4DS5"></i>Ifergan, Maxim, Renana Keydar, Omri Abend, and Amit Pinchevski. 2024. “Identifying Narrative Patterns and Outliers in Holocaust Testimonies Using Topic Modeling.” In <i>Proceedings of the First Workshop on Holocaust Testimonies as Language Resources (HTRes) @ LREC-COLING 2024</i>, 44–52. Torino.</div>
  <div class="csl-entry"><i id="zotero|20217732/48CHG28V"></i>J., Paul, and Else J. 1993. FZH/WdE 0460 Interview by Patrick Wagner. Werkstatt der Erinnerung (WdE). <a href="https://portal.oral-history.digital/fzh-wde/de/interviews/fzh-wde0460">https://portal.oral-history.digital/fzh-wde/de/interviews/fzh-wde0460</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/6QS5ZLRL"></i>Jäger, Jens. 2018. “Heimat (English Version).” In <i>Docupedia-Zeitgeschichte</i>. <a href="https://doi.org/10.14765/zzf.dok.2.1192.v1">https://doi.org/10.14765/zzf.dok.2.1192.v1</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/TZBHMXAR"></i>Khodorchenko, Maria, Nikolay Butakov, and Denis Nasonov. 2022. “Towards Better Evaluation of Topic Model Quality.” In , 128–34. Tampere, Finland: IEEE. <a href="https://doi.org/10.23919/FRUCT56874.2022.9953874">https://doi.org/10.23919/FRUCT56874.2022.9953874</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/P7TX8MW9"></i>Köchling-Farahwaran, Juliane. 2018. <i>Zur Bedeutung von Heimat für ältere Migrantinnen und Migranten</i>. <a href="https://www.peterlang.com/document/1057521">https://www.peterlang.com/document/1057521</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/UM29IRL6"></i>König, Mareike. 2019. “Digitale Methoden in der Geschichtswissenschaft: Definitionen, Anwendungen, Herausforderungen.” <i>BIOS – Zeitschrift für Biographieforschung, Oral History und Lebensverlaufsanalysen</i> 30 (1-2/2017): 7–21. <a href="https://doi.org/10.3224/bios.v30i1-2.02">https://doi.org/10.3224/bios.v30i1-2.02</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/MYVQS8JW"></i>Korfkamp, Jens, and Ulrich Steuten. 2022. <i>Was ist Heimat? Klärung eines umkämpften Begriffs</i>. Politisches Fachbuch. Frankfurt/M: Wochenschau Verlag.</div>
  <div class="csl-entry"><i id="zotero|20217732/XDEZMGN2"></i>Krautter, Benjamin. 2024. “The Scales of (Computational) Literary Studies: Martin Mueller’s Concept of Scalable Reading in Theory and Practice.” In <i>Zoomland: Exploring Scale in Digital History and Humanities</i>, edited by Florentina Armaselu and Andreas Fickers, 261–86. De Gruyter Oldenbourg. <a href="https://www.degruyterbrill.com/document/doi/10.1515/9783111317779-011/html?lang=de">https://www.degruyterbrill.com/document/doi/10.1515/9783111317779-011/html?lang=de</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/R3FP85YZ"></i>Kück, Svenja. 2021. <i>Heimat und Migration: ein transdisziplinärer Ansatz anhand biographischer Interviews mit geflüchteten Menschen in Deutschland</i>. Sozial- und Kulturgeographie, Band 43. Bielefeld: Transcript.</div>
  <div class="csl-entry"><i id="zotero|20217732/BLCW8FH6"></i>Lau, Jey Han, David Newman, and Timothy Baldwin. 2014. “Machine Reading Tea Leaves: Automatically Evaluating Topic Coherence and Topic Model Quality.” In <i>Proceedings of the 14th Conference of the European Chapter of the Association for Computational Linguistics</i>, edited by Shuly Wintner, Sharon Goldwater, and Stefan Riezler, 530–39. Gothenburg, Sweden: Association for Computational Linguistics. <a href="https://doi.org/10.3115/v1/E14-1056">https://doi.org/10.3115/v1/E14-1056</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/72D4T9FI"></i>Leh, Almut. 2023. “Oral-History-Interviews als (digitale) Forschungsdaten: Von der Nachprüfbarkeit zur Nachnutzbarkeit – Forschungsdaten in der Geschichtswissenschaft.” In <i>Historische Biographik und kritische Prosopographie als Instrumente in den Geschichtswissenschaften</i>, edited by Helmuth Albrecht, Michael Farrenkopf, Helmut Maier, and Torsten Meyer, 59–74. De Gruyter. <a href="https://doi.org/10.1515/9783111137063-004">https://doi.org/10.1515/9783111137063-004</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/UBAJF6WP"></i>Lehmann, Albrecht. 1991. <i>Im Fremden ungewollt zuhaus. Flüchtlinge und Vertriebene in Westdeutschland 1945–1990</i>. München: C. H. Beck.</div>
  <div class="csl-entry"><i id="zotero|20217732/3HZ6JKFA"></i>M., Vitaly, and Victoria M. 2021. MFL20006. Erzählte Lebensgeschichten von Menschen mit Fluchterfahrung von 1945 bis heute Museum Friedland. <a href="https://www.museum-friedland.de">https://www.museum-friedland.de</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/FEDZL2LS"></i>McCallum, Andrew Kachites. 2002. “MALLET: A Machine Learning for Language Toolkit.” <a href="http://mallet.cs.umass.edu">http://mallet.cs.umass.edu</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/699XM8FV"></i>Mimno, David, Hanna Wallach, Edmund Talley, Miriam Leenders, and Andrew McCallum. 2011. “Optimizing Semantic Coherence in Topic Models.” In <i>Proceedings of the 2011 Conference on Empirical Methods in Natural Language Processing</i>, edited by Regina Barzilay and Mark Johnson, 262–72. Edinburgh, Scotland, UK: Association for Computational Linguistics. <a href="https://aclanthology.org/D11-1024/">https://aclanthology.org/D11-1024/</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/YS9UZ9PJ"></i>Miner, Adam S, Sheridan A Stewart, Meghan C Halley, Laura K Nelson, and Eleni Linos. 2023. “Formally Comparing Topic Models and Human-Generated Qualitative Coding of Physician Mothers’ Experiences of Workplace Discrimination.” <i>Big Data &#38; Society</i> 10 (1). <a href="https://doi.org/10.1177/20539517221149106">https://doi.org/10.1177/20539517221149106</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/3ELLUTS7"></i>Mitzscherlich, Beate. 1997. <i>“Heimat ist etwas, was ich mache”: eine psychologische Untersuchung zum individuellen Prozeß von Beheimatung</i>. 1. Aufl. Münchner Studien zur Kultur- und Sozialpsychologie 9. Pfaffenweiler: Centaurus-Verl.-Ges.</div>
  <div class="csl-entry"><i id="zotero|20217732/6KAVA5YG"></i>———. 2019. “Heimat als subjektive Konstruktion: Beheimatung als aktiver Prozess.” In <i>Heimat global: Modelle, Praxen und Medien der Heimatkonstruktion</i>, edited by Edoardo Costadura, Klaus Ries, and Christiane Wiesenfeldt, 183–96. transcript Verlag. <a href="https://www.degruyterbrill.com/document/doi/10.1515/9783839445884-010/html?lang=de">https://www.degruyterbrill.com/document/doi/10.1515/9783839445884-010/html?lang=de</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/SMT6TLS8"></i>Möbus, Dennis. 2020. “Holleriths Vermächtnis – ein Beitrag zur Geschichte von Frauen in der EDV. Topic Modeling als Methode digitaler Sekundäranalyse lebensgeschichtlicher Interviews.” <i>BIOS – Zeitschrift für Biographieforschung, Oral History und Lebensverlaufsanalysen</i>. <a href="https://budrich-journals.de/index.php/bios/article/view/39938">https://budrich-journals.de/index.php/bios/article/view/39938</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/KD9I7NCG"></i>———. 2025. “Interview Chronology Analysis (ICA): Verläufe von (lebensgeschichtlichen) Interviews visuell analysieren.” In <i>Under Construction: Book of Abstracts</i>, edited by Nils Reiter, Thomas Haider, Daniel Kababgi, and Hendrik Buschmeier, 469–71. <a href="https://doi.org/10.5281/zenodo.15269143">https://doi.org/10.5281/zenodo.15269143</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/5KWU92SD"></i>Möbus, Dennis, Philipp Bayerschmidt, Tobias Hodel, and Ina Serif. 2026. “Topic Modeling für die Geschichtswissenschaft.” ZfdG Working Paper 5. Wolfenbüttel: Forschungsverbund Marbach Weimar Wolfenbüttel. <a href="https://zfdg.de/wp_2026b">https://zfdg.de/wp_2026b</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/QQDW3Z4W"></i>Moody, Christopher E. 2016. “Mixing Dirichlet Topic Models and Word Embeddings to Make Lda2vec.” arXiv. <a href="https://doi.org/10.48550/arXiv.1605.02019">https://doi.org/10.48550/arXiv.1605.02019</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/EE7GSR9Z"></i>Moretti, Franco. 2000. “Conjectures on World Literature.” <i>New Left Review</i> 1 (January): 54–68. <a href="https://doi.org/10.64590/hxj">https://doi.org/10.64590/hxj</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/8JGSE2WK"></i>Nelson, Laura K. 2020. “Computational Grounded Theory: A Methodological Framework.” <i>Sociological Methods &#38; Research</i> 49 (1): 3–42. <a href="https://doi.org/10.1177/0049124117729703">https://doi.org/10.1177/0049124117729703</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/ZIGUYY9P"></i>Newman, David, Jey Han Lau, Karl Grieser, and Timothy Baldwin. 2010. “Automatic Evaluation of Topic Coherence.” In <i>Human Language Technologies: The 2010 Annual Conference of the North American Chapter of the Association for Computational Linguistics</i>, edited by Ron Kaplan, Jill Burstein, Mary Harper, and Gerald Penn, 100–108. Los Angeles, California: Association for Computational Linguistics. <a href="https://aclanthology.org/N10-1012/">https://aclanthology.org/N10-1012/</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/DDQTN947"></i>Niekler, Andreas, Gregor Wiedemann, and Gerhard Heyer. 2017. “Leipzig Corpus Miner - A Text Mining Infrastructure for Qualitative Data Analysis.” arXiv. <a href="https://doi.org/10.48550/arXiv.1707.03253">https://doi.org/10.48550/arXiv.1707.03253</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/NTTCKAGE"></i>Niethammer, Lutz. (1985) 2012. “Fragen – Antworten – Fragen. Methodische Erfahrungen und Erwägungen zur Oral History.” In <i>Oral history</i>, edited by Julia Obertreis, 31–71. Basistexte Geschichte, Bd. 8. Stuttgart: Steiner.</div>
  <div class="csl-entry"><i id="zotero|20217732/L7LCZ2SY"></i>Oesterhelt, Anja. 2022. <i>Geschichte der Heimat: Zur Genese ihrer Semantik in Literatur, Religion, Recht und Wissenschaft</i>. De Gruyter. <a href="https://doi.org/10.1515/9783110707847">https://doi.org/10.1515/9783110707847</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/LJKQKBSD"></i>Oral-History.Digital. n.d. “Oral-History.Digital.” Accessed November 28, 2026. <a href="https://portal.oral-history.digital/de">https://portal.oral-history.digital/de</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/GYVTICFJ"></i>Pagenstecher, Cord. 2017. “Oral History und Digital Humanities.” <i>BIOS – Zeitschrift für Biographieforschung, Oral History und Lebensverlaufsanalysen</i>. <a href="https://budrich-journals.de/index.php/bios/article/view/33246">https://budrich-journals.de/index.php/bios/article/view/33246</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/SHS3GQ2V"></i>———. 2024. “Oral-History.Digital: Eine Erschließungs- und Rechercheplattform für audiovisuelle narrative Forschungsdaten.” <i>o-bib</i> 11 (1): 1–8. <a href="https://doi.org/10.5282/o-bib/6007">https://doi.org/10.5282/o-bib/6007</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/N9AAUZEZ"></i>Pham, Chau, Alexander Hoyle, Simeng Sun, Philip Resnik, and Mohit Iyyer. 2024. “TopicGPT: A Prompt-Based Topic Modeling Framework.” In <i>Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)</i>, 2956–84. Mexico City, Mexico: Association for Computational Linguistics. <a href="https://doi.org/10.18653/v1/2024.naacl-long.164">https://doi.org/10.18653/v1/2024.naacl-long.164</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/SZ7MC83I"></i>Presner, Todd. 2016. “The Ethics of the Algorithm: Close and Distant Listening to the Shoah Foundation Visual History Archive.” In <i>Probing the Ethics of Holocaust Culture</i>, edited by Claudio Fogu, Wulf Kansteiner, and Todd Presner, 175–202. Cambridge, MA: Harvard University Press,.</div>
  <div class="csl-entry"><i id="zotero|20217732/WHIQW7ZF"></i>Rawson, Katie, and Trevor Muñoz. 2019. “Against Cleaning,” 2019. <a href="https://dhdebates.gc.cuny.edu/read/untitled-f2acf72c-a469-49d8-be35-67f9ac1e3a60/section/07154de9-4903-428e-9c61-7a92a6f22e51">https://dhdebates.gc.cuny.edu/read/untitled-f2acf72c-a469-49d8-be35-67f9ac1e3a60/section/07154de9-4903-428e-9c61-7a92a6f22e51</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/CXQ3VQDY"></i>Řehůřek, Radim. n.d. “Gensim.” Python. RARE Technologies. <a href="https://radimrehurek.com/gensim/">https://radimrehurek.com/gensim/</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/UYJSBVJV"></i>Řehůřek, Radim, and Petr Sojka. 2010. “Software Framework for Topic Modelling with Large Corpora.” In <i>Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks</i>, 45–50. Valletta: ELRA.</div>
  <div class="csl-entry"><i id="zotero|20217732/A7RFH9BZ"></i>Rieker, Yvonne. 2003. <i>“Ein Stück Heimat findet man ja immer”: die italienische Einwanderung in die Bundesrepublik</i>. 1. Aufl. Essen: Klartext-Verl.</div>
  <div class="csl-entry"><i id="zotero|20217732/R2K98APE"></i>Röder, Michael, Andreas Both, and Alexander Hinneburg. 2015. “Exploring the Space of Topic Coherence Measures.” In <i>Proceedings of the Eighth ACM International Conference on Web Search and Data Mining</i>, 399–408. Shanghai China: ACM. <a href="https://doi.org/10.1145/2684822.2685324">https://doi.org/10.1145/2684822.2685324</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/9AQGA6VS"></i>Rosenthal, Gabriele. 1995. <i>Erlebte und erzählte Lebensgeschichte. Gestalt und Struktur biographischer Selbstbeschreibungen</i>. Frankfurt am Main / New York: Campus.</div>
  <div class="csl-entry"><i id="zotero|20217732/38BJ66LM"></i>Sala, Roberto. 2007. “Vom Fremdarbeiter zum Gastarbeiter. Die Anwerbung italienischer Arbeitskräfte für die deutsche Wirtschaft (1938–1973).” <i>Vierteljahrshefte für Zeitgeschichte</i> 55 (1): 93–120. <a href="https://doi.org/10.1524/vfzg.2007.55.1.93">https://doi.org/10.1524/vfzg.2007.55.1.93</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/ZDNGPUF3"></i>Scharnowski, Susanne. 2019. <i>Heimat: Geschichte eines Missverständnisses</i>. Darmstadt: wbg Academic.</div>
  <div class="csl-entry"><i id="zotero|20217732/57DGI79N"></i>Schofield, Alexandra, Måns Magnusson, and David Mimno. 2017. “Pulling Out the Stops: Rethinking Stopword Removal for Topic Models.” In <i>Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers</i>, edited by Mirella Lapata, Phil Blunsom, and Alexander Koller, 432–36. Valencia, Spain: Association for Computational Linguistics. <a href="https://aclanthology.org/E17-2069/">https://aclanthology.org/E17-2069/</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/7G6V3JZC"></i>Shi, Hanyu, Martin Gerlach, Isabel Diersen, Doug Downey, and Luis Amaral. 2019. “A New Evaluation Framework for Topic Modeling Algorithms Based on Synthetic Corpora.” In <i>Proceedings of the Twenty-Second International Conference on Artificial Intelligence and Statistics</i>, 816–26. PMLR. <a href="https://proceedings.mlr.press/v89/shi19a.html">https://proceedings.mlr.press/v89/shi19a.html</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/WQIJRWL6"></i>Simmler, Severin, Thorsten Vitt, and Steffen Pielström. 2019. “Topic Modeling with Interactive Visualizations in a GUI Tool.” In . Utrecht: DataverseNL. <a href="https://doi.org/10.34894/ENV3TX">https://doi.org/10.34894/ENV3TX</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/6HQ8ZVGC"></i>Trainin, Itamar, Renana Keydar, and Amit Pinchevski. 2026. “The Shape of Testimony: A Scalable Framework for Oral History Archive Comparison.” In <i>Proceedings of The Second Workshop on Holocaust Testimonies as Language Resources (HTRes)</i>, edited by Isuri Anuradha and Martin Wynne, 47–58. Palma, Mallorca: ELRA. <a href="https://doi.org/10.48550/arXiv.2605.21623">https://doi.org/10.48550/arXiv.2605.21623</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/TSAGIF9P"></i>Wagner, Eitan, Renana Keydar, Amit Pinchevski, and Omri Abend. 2022. “Topical Segmentation of Spoken Narratives: A Test Case on Holocaust Survivor Testimonies.” In <i>Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing</i>, edited by Yoav Goldberg, Zornitsa Kozareva, and Yue Zhang, 6809–21. Abu Dhabi, United Arab Emirates: Association for Computational Linguistics. <a href="https://doi.org/10.18653/v1/2022.emnlp-main.457">https://doi.org/10.18653/v1/2022.emnlp-main.457</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/5TSGYEK2"></i>Wilkinson, Mark D., Michel Dumontier, IJsbrand Jan Aalbersberg, Gabrielle Appleton, Myles Axton, Arie Baak, Niklas Blomberg, et al. 2016. “The FAIR Guiding Principles for Scientific Data Management and Stewardship.” <i>Scientific Data</i> 3 (1): 160018. <a href="https://doi.org/10.1038/sdata.2016.18">https://doi.org/10.1038/sdata.2016.18</a>.</div>
  <div class="csl-entry"><i id="zotero|20217732/M2QTZUFP"></i>Xing, Linzi, Michael J. Paul, and Giuseppe Carenini. 2019. “Evaluating Topic Quality with Posterior Variability.” In <i>Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)</i>, edited by Kentaro Inui, Jing Jiang, Vincent Ng, and Xiaojun Wan, 3471–77. Hong Kong, China: Association for Computational Linguistics. <a href="https://doi.org/10.18653/v1/D19-1349">https://doi.org/10.18653/v1/D19-1349</a>.</div>
</div>
<!-- BIBLIOGRAPHY END -->
<!-- #endregion -->
