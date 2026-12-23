import { LANGUAGES, type PitchLanguage } from '@/lib/language';
import { errorText } from '@/lib/format';
import { useAuth } from '@/stores/auth';
import { toast } from '@/stores/toast';
import { Choices } from './Choices';

/** The language this account pitches in. Saved when it changes. */
export function LanguagePicker() {
  const { account, update } = useAuth();
  const current = LANGUAGES.find(l => l.id === account?.language) ?? LANGUAGES[0];
  return (
    <div>
      <Choices<PitchLanguage>
        label="Pitch language"
        value={current.id}
        options={LANGUAGES}
        onChange={language => update({ language }).catch(e => toast(errorText(e), 'error'))}
      />
      <p className="hint mt-1.5">{current.hint}</p>
    </div>
  );
}
