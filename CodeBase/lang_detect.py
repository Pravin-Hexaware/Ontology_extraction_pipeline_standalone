'''1. English
The project requirements have been documented successfully.
2. French
Les exigences du projet ont été documentées avec succès.
3. German
Die Projektanforderungen wurden erfolgreich dokumentiert.
4. Spanish
Los requisitos del proyecto se han documentado correctamente.
5. Italian
I requisiti del progetto sono stati documentati con successo.
6. Portuguese
Os requisitos do projeto foram documentados com sucesso.
7. Dutch
De projectvereisten zijn succesvol gedocumenteerd.
8. Swedish
Projektkraven har dokumenterats framgångsrikt.
9. Danish
Projektkravene er blevet dokumenteret med succes.
10. Norwegian
Prosjektkravene har blitt dokumentert på en vellykket måte.
11. Finnish
Projektin vaatimukset on dokumentoitu onnistuneesti.
12. Polish
Wymagania projektu zostały pomyślnie udokumentowane.
13. Czech
Požadavky projektu byly úspěšně zdokumentovány.
14. Slovak
Požiadavky projektu boli úspešne zdokumentované.
15. Hungarian
A projekt követelményeit sikeresen dokumentálták.
16. Romanian
Cerințele proiectului au fost documentate cu succes.
17. Turkish
Proje gereksinimleri başarıyla dokümante edilmiştir.
18. Greek
Οι απαιτήσεις του έργου τεκμηριώθηκαν με επιτυχία.
19. Russian
Требования проекта были успешно задокументированы.
20. Ukrainian
Вимоги проєкту були успішно задокументовані.
21. Arabic
تم توثيق متطلبات المشروع بنجاح.
22. Hebrew
דרישות הפרויקט תועדו בהצלחה.

28. Chinese (Simplified)
项目需求已成功记录。
29. Japanese
プロジェクトの要件は正常に文書化されました。
30. Korean
프로젝트 요구사항이 성공적으로 문서화되었습니다.'''

# import langid
#
# LANGUAGES = {
#     "en": "English",
#     "fr": "French",
#     "de": "German",
#     "sv": "Swedish",
#     "es": "Spanish",
#     "it": "Italian",
#     "pt": "Portuguese",
#     "nl": "Dutch",
#     "ru": "Russian",
#     "zh": "Chinese",
#     "ja": "Japanese",
#     "ko": "Korean",
#     "hi": "Hindi",
#     "ta": "Tamil",
#     "te": "Telugu",
#     "kn": "Kannada",
#     "ml": "Malayalam",
#     "ar": "Arabic"
# }
#
# text = "Вимоги проєкту були успішно задокументовані."
# lang_code, score = langid.classify(text)
# print(f"Language Code : {lang_code}")
# print(f"Language Name : {LANGUAGES.get(lang_code, lang_code)}")
# print(f"Confidence    : {score}")


#99% Accurate
from lingua import LanguageDetectorBuilder

detector = LanguageDetectorBuilder.from_all_languages().build()

result = detector.compute_language_confidence_values(
    """Привет, как дела сегодня?.Требования проекта были успешно задокументированы."""
)

for item in result[:5]:
    print(item.language, item.value)


