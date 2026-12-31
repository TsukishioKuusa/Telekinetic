/* ---------------------------------------------------------------------------
   EDIT THIS FILE to change the links, the related work and the contributors.
   Save, then reload the page. Nothing else needs to change.
   An empty url ("") shows as a dashed "Link coming soon" slot.
--------------------------------------------------------------------------- */
window.CONTENT = {

  // The project's own links. The first two also feed the buttons at the top of the page.
  links: [
    { name: "Paper", note: "Full benchmark report (PDF)", url: "https://github.com/TsukishioKuusa/Telekinetic/blob/main/paper/main.pdf" },
    { name: "Code", note: "Everything on this page, on GitHub", url: "https://github.com/TsukishioKuusa/Telekinetic" },
    { name: "Demo video", note: "The arm and the headband together", url: "" },
    { name: "Slides", note: "Talk or course presentation", url: "" },
  ],

  // Papers, software and datasets this project builds on.
  related: [
    { kind: "Decoder", title: "EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces", by: "Lawhern et al., J. Neural Eng., 2018", url: "https://doi.org/10.1088/1741-2552/aace8c" },
    { kind: "Decoder", title: "Universal Brain", by: "Meta Platforms, software and pretrained weights (CC BY-NC 4.0)", url: "https://github.com/facebookresearch/universal-brain" },
    { kind: "Decoder", title: "Deep learning with convolutional neural networks for EEG decoding and visualization", by: "Schirrmeister et al., Hum. Brain Mapp., 2017", url: "https://doi.org/10.1002/hbm.23730" },
    { kind: "Dataset", title: "HEROIC: a platform for remote collection of EEG data using consumer-grade brain wearables", by: "Sugden et al., BMC Bioinformatics, 2024 (dataset A)", url: "https://doi.org/10.1186/s12859-024-05865-9" },
    { kind: "Dataset", title: "EEG dataset of consumer- and research-grade systems", by: "Lee et al., Sci. Data, 2026 (dataset B)", url: "https://doi.org/10.1038/s41597-026-06962-5" },
    { kind: "Background", title: "Choosing MUSE: validation of a low-cost, portable EEG system for ERP research", by: "Krigolson et al., Front. Neurosci., 2017", url: "https://doi.org/10.3389/fnins.2017.00109" },
    { kind: "Background", title: "EEG differences between eyes-closed and eyes-open resting conditions", by: "Barry et al., Clin. Neurophysiol., 2007", url: "https://doi.org/10.1016/j.clinph.2007.07.028" },
    { kind: "Your pick", title: "Add another related work here", by: "Edit docs/content.js", url: "" },
  ],

  // One entry per person. Empty fields show as "To be added" when the card is opened.
  // photo: put a square picture in docs/team/ and write "team/name.jpg"; without one, a signal pattern is drawn.
  // work: drafted from the Git history. Please check and correct it.
  team: [
    {
      name: "Nguyen Huong Giang", role: "", affiliation: "", photo: "",
      bio: "",
      work: ["Offline two-key benchmark on public Muse 2 data", "EEGNet and Universal Brain comparison", "Pilot analysis and the report"],
      links: { GitHub: "", Email: "", Website: "" },
    },
    {
      name: "Anatralmao", role: "", affiliation: "", photo: "",
      bio: "",
      work: ["Two-key arm control and headband reconnection", "Raspberry Pi arm server and its safety stops", "Volunteer recordings P01 to P04"],
      links: { GitHub: "", Email: "", Website: "" },
    },
    {
      name: "TsukishioKuusa", role: "", affiliation: "", photo: "",
      bio: "",
      work: ["First replay prototype from EEG to arm", "Noise-filtering pipeline", "Universal Brain in the pipeline"],
      links: { GitHub: "https://github.com/TsukishioKuusa", Email: "", Website: "" },
    },
    {
      name: "Trần Khoa Tùng", role: "", affiliation: "", photo: "",
      bio: "",
      work: ["Started the project repository"],
      links: { GitHub: "", Email: "", Website: "" },
    },
  ],
};
