/** Pitch language: English, French, or detected from what the speaker says. */
export type PitchLanguage = 'en' | 'fr' | 'auto';

export const LANGUAGES: { id: PitchLanguage; label: string; hint: string }[] = [
  { id: 'en', label: 'English', hint: 'English fillers and word choice.' },
  { id: 'fr', label: 'Français', hint: 'French fillers and word choice, and notes in French.' },
  { id: 'auto', label: 'Either', hint: 'Listens to your first sentences to tell English from French.' },
];

export const spokenLabel = (lang?: string | null) => (lang === 'fr' ? 'Français' : lang === 'en' ? 'English' : null);
